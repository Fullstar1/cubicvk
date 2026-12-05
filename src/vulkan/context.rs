//! Vulkan loader, instance, surface, physical device selection and logical device (ash 0.38).

use std::ffi::CStr;
use std::path::PathBuf;

use anyhow::{anyhow, Context, Result};
use ash::{khr, vk};
use raw_window_handle::{HasDisplayHandle, HasWindowHandle};
use winit::window::Window;

pub struct VkContext {
    /// Keeps the dynamically loaded Vulkan library resident until `Drop` completes.
    #[allow(dead_code)]
    pub entry: ash::Entry,
    pub instance: ash::Instance,
    pub surface_loader: khr::surface::Instance,
    pub surface: vk::SurfaceKHR,
    pub physical_device: vk::PhysicalDevice,
    pub device: ash::Device,
    pub queue: vk::Queue,
    pub command_pool: vk::CommandPool,
    pub swapchain_loader: khr::swapchain::Device,
}

impl VkContext {
    pub fn new(window: &Window) -> Result<Self> {
        let entry = load_vulkan_entry()?;

        let display_handle = window.display_handle()?.as_raw();
        let window_handle = window.window_handle()?.as_raw();

        let mut instance_exts = ash_window::enumerate_required_extensions(display_handle)
            .context("Failed to enumerate required Vulkan surface extensions")?
            .to_vec();
        let mut create_flags = vk::InstanceCreateFlags::empty();

        // Lets the loader expose "portability" drivers such as MoltenVK on macOS.
        // Only requested when the loader actually offers it.
        let available =
            unsafe { entry.enumerate_instance_extension_properties(None) }.unwrap_or_default();
        let has_portability = available.iter().any(|ext| {
            ext.extension_name_as_c_str()
                .is_ok_and(|name| name == khr::portability_enumeration::NAME)
        });
        if has_portability {
            instance_exts.push(khr::portability_enumeration::NAME.as_ptr());
            create_flags |= vk::InstanceCreateFlags::ENUMERATE_PORTABILITY_KHR;
        }

        // Only Vulkan 1.0 core features are used, so request 1.0 for maximum driver support.
        let app_info = vk::ApplicationInfo::default()
            .application_name(c"CubicVK")
            .application_version(vk::make_api_version(0, 0, 1, 0))
            .engine_name(c"CubicVK")
            .engine_version(vk::make_api_version(0, 0, 1, 0))
            .api_version(vk::API_VERSION_1_0);

        let instance_info = vk::InstanceCreateInfo::default()
            .application_info(&app_info)
            .enabled_extension_names(&instance_exts)
            .flags(create_flags);

        let instance = unsafe { entry.create_instance(&instance_info, None) }
            .context("Failed to create Vulkan instance")?;

        let surface_loader = khr::surface::Instance::new(&entry, &instance);
        let surface = unsafe {
            ash_window::create_surface(&entry, &instance, display_handle, window_handle, None)
        }
        .context("Failed to create Vulkan window surface")?;

        let (physical_device, queue_family) =
            pick_physical_device(&instance, &surface_loader, surface)?;

        let mut device_exts = vec![khr::swapchain::NAME.as_ptr()];
        if has_device_extension(&instance, physical_device, c"VK_KHR_portability_subset") {
            device_exts.push(c"VK_KHR_portability_subset".as_ptr());
        }

        let priorities = [1.0f32];
        let queue_info = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(queue_family)
            .queue_priorities(&priorities)];

        let device_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queue_info)
            .enabled_extension_names(&device_exts);

        let device = unsafe { instance.create_device(physical_device, &device_info, None) }
            .context("Failed to create logical Vulkan device")?;

        let queue = unsafe { device.get_device_queue(queue_family, 0) };

        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(queue_family)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        let command_pool = unsafe { device.create_command_pool(&pool_info, None) }
            .context("Failed to create command pool")?;

        let swapchain_loader = khr::swapchain::Device::new(&instance, &device);

        Ok(Self {
            entry,
            instance,
            surface_loader,
            surface,
            physical_device,
            device,
            queue,
            command_pool,
            swapchain_loader,
        })
    }

    pub fn find_memory_type(&self, type_bits: u32, flags: vk::MemoryPropertyFlags) -> Result<u32> {
        let props = unsafe {
            self.instance
                .get_physical_device_memory_properties(self.physical_device)
        };
        (0..props.memory_type_count)
            .find(|&i| {
                (type_bits & (1 << i)) != 0
                    && props.memory_types[i as usize]
                        .property_flags
                        .contains(flags)
            })
            .ok_or_else(|| anyhow!("No compatible Vulkan memory type for flags {flags:?}"))
    }

    /// Records and runs a one-shot command buffer, then waits for it to finish.
    /// Only used during startup (texture upload), never per frame.
    pub fn immediate_submit<F: FnOnce(vk::CommandBuffer)>(&self, record: F) -> Result<()> {
        let alloc = vk::CommandBufferAllocateInfo::default()
            .command_pool(self.command_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        let cmd = unsafe { self.device.allocate_command_buffers(&alloc)? }[0];

        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        unsafe {
            self.device.begin_command_buffer(cmd, &begin)?;
            record(cmd);
            self.device.end_command_buffer(cmd)?;
            let cmds = [cmd];
            let submit = [vk::SubmitInfo::default().command_buffers(&cmds)];
            self.device
                .queue_submit(self.queue, &submit, vk::Fence::null())?;
            self.device.queue_wait_idle(self.queue)?;
            self.device.free_command_buffers(self.command_pool, &cmds);
        }
        Ok(())
    }
}

impl Drop for VkContext {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            self.device.destroy_command_pool(self.command_pool, None);
            self.device.destroy_device(None);
            self.surface_loader.destroy_surface(self.surface, None);
            self.instance.destroy_instance(None);
        }
    }
}

/// Loads the Vulkan runtime. Besides the system loader, this also tries a loader or
/// MoltenVK placed next to the executable, and Homebrew's lib directories on macOS
/// (they are not on the default `dlopen` search path).
fn load_vulkan_entry() -> Result<ash::Entry> {
    let first_err = match unsafe { ash::Entry::load() } {
        Ok(entry) => return Ok(entry),
        Err(err) => err,
    };

    let lib_names: &[&str] = if cfg!(target_os = "macos") {
        &["libvulkan.1.dylib", "libvulkan.dylib", "libMoltenVK.dylib"]
    } else if cfg!(windows) {
        &["vulkan-1.dll"]
    } else {
        &["libvulkan.so.1", "libvulkan.so"]
    };

    let mut dirs: Vec<PathBuf> = Vec::new();
    if let Some(exe_dir) = std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(PathBuf::from))
    {
        dirs.push(exe_dir);
    }
    if cfg!(target_os = "macos") {
        dirs.push(PathBuf::from("/opt/homebrew/lib"));
        dirs.push(PathBuf::from("/usr/local/lib"));
    }

    for path in dirs
        .iter()
        .flat_map(|dir| lib_names.iter().map(move |name| dir.join(name)))
    {
        if !path.is_file() {
            continue;
        }
        if let Ok(entry) = unsafe { ash::Entry::load_from(&path) } {
            log::info!("Loaded Vulkan runtime from {}", path.display());
            return Ok(entry);
        }
    }

    Err(anyhow!(
        "Failed to load the Vulkan runtime ({first_err}). Install a GPU driver with Vulkan \
         support (Windows: vulkan-1.dll, Linux: libvulkan1, macOS: `brew install molten-vk \
         vulkan-loader`)."
    ))
}

fn has_device_extension(
    instance: &ash::Instance,
    pdevice: vk::PhysicalDevice,
    name: &CStr,
) -> bool {
    let Ok(exts) = (unsafe { instance.enumerate_device_extension_properties(pdevice) }) else {
        return false;
    };
    exts.iter().any(|ext| {
        ext.extension_name_as_c_str()
            .is_ok_and(|ext_name| ext_name == name)
    })
}

fn pick_physical_device(
    instance: &ash::Instance,
    surface_loader: &khr::surface::Instance,
    surface: vk::SurfaceKHR,
) -> Result<(vk::PhysicalDevice, u32)> {
    let devices = unsafe { instance.enumerate_physical_devices() }
        .context("Failed to enumerate Vulkan GPUs")?;

    let mut best: Option<(i32, vk::PhysicalDevice, u32)> = None;

    for pd in devices {
        if !has_device_extension(instance, pd, khr::swapchain::NAME) {
            continue;
        }
        let families = unsafe { instance.get_physical_device_queue_family_properties(pd) };
        let chosen_family = families.iter().enumerate().find_map(|(idx, family)| {
            let idx = idx as u32;
            let graphics = family.queue_flags.contains(vk::QueueFlags::GRAPHICS);
            let present = unsafe {
                surface_loader
                    .get_physical_device_surface_support(pd, idx, surface)
                    .unwrap_or(false)
            };
            (graphics && present).then_some(idx)
        });
        let Some(family) = chosen_family else {
            continue;
        };

        let props = unsafe { instance.get_physical_device_properties(pd) };
        let score = match props.device_type {
            vk::PhysicalDeviceType::DISCRETE_GPU => 1000,
            vk::PhysicalDeviceType::INTEGRATED_GPU => 500,
            vk::PhysicalDeviceType::VIRTUAL_GPU => 200,
            _ => 100,
        };
        if best.is_none_or(|(best_score, _, _)| score > best_score) {
            best = Some((score, pd, family));
        }
    }

    let (_, pd, family) =
        best.ok_or_else(|| anyhow!("No Vulkan GPU with graphics + present support found"))?;
    let props = unsafe { instance.get_physical_device_properties(pd) };
    if let Ok(name) = props.device_name_as_c_str() {
        log::info!("Selected Vulkan GPU: {}", name.to_string_lossy());
    }
    Ok((pd, family))
}
