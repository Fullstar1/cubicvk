//! Vulkan instance, surface, physical device selection, and logical device setup (ash 0.38).

use std::ffi::CStr;

use anyhow::{anyhow, Context, Result};
use ash::{khr, vk};
use raw_window_handle::{HasDisplayHandle, HasWindowHandle};
use winit::window::Window;

pub struct VkContext {
    /// Kept alive so the dynamically loaded Vulkan library stays resident until `Drop` completes.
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
        let entry = unsafe { ash::Entry::load() }
            .context("Failed to load Vulkan runtime loader (vulkan-1.dll / libvulkan.so.1 / MoltenVK)")?;

        let display_handle = window.display_handle()?.as_raw();
        let window_handle = window.window_handle()?.as_raw();

        let mut instance_exts = ash_window::enumerate_required_extensions(display_handle)
            .context("Failed to enumerate required Vulkan surface extensions")?
            .to_vec();

        #[allow(unused_mut)]
        let mut create_flags = vk::InstanceCreateFlags::empty();

        #[cfg(target_os = "macos")]
        {
            instance_exts.push(khr::portability_enumeration::NAME.as_ptr());
            create_flags |= vk::InstanceCreateFlags::ENUMERATE_PORTABILITY_KHR;
        }

        let app_info = vk::ApplicationInfo::default()
            .application_name(c"CubicVK")
            .application_version(vk::make_api_version(0, 0, 1, 0))
            .engine_name(c"CubicVK")
            .engine_version(vk::make_api_version(0, 0, 1, 0))
            .api_version(vk::make_api_version(0, 1, 2, 0));

        let instance_info = vk::InstanceCreateInfo::default()
            .application_info(&app_info)
            .enabled_extension_names(&instance_exts)
            .flags(create_flags);

        let instance = unsafe { entry.create_instance(&instance_info, None) }
            .context("Failed to create Vulkan 1.2 instance")?;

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
        for i in 0..props.memory_type_count {
            let supported = (type_bits & (1 << i)) != 0;
            let has_flags = props.memory_types[i as usize]
                .property_flags
                .contains(flags);
            if supported && has_flags {
                return Ok(i);
            }
        }
        Err(anyhow!("No compatible Vulkan memory type for flags {flags:?}"))
    }

    /// Executes a short one-shot GPU transfer command buffer and waits for completion.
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
            .map(|c| c == name)
            .unwrap_or(false)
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
        let mut chosen_family = None;
        for (idx, q) in families.iter().enumerate() {
            let supports_gfx = q.queue_flags.contains(vk::QueueFlags::GRAPHICS);
            let supports_present = unsafe {
                surface_loader
                    .get_physical_device_surface_support(pd, idx as u32, surface)
                    .unwrap_or(false)
            };
            if supports_gfx && supports_present {
                chosen_family = Some(idx as u32);
                break;
            }
        }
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
        if best.map(|(s, _, _)| score > s).unwrap_or(true) {
            best = Some((score, pd, family));
        }
    }

    let (_, pd, family) = best.ok_or_else(|| anyhow!("No Vulkan GPU with graphics+present support found"))?;
    let props = unsafe { instance.get_physical_device_properties(pd) };
    if let Ok(name) = props.device_name_as_c_str() {
        log::info!("Selected Vulkan GPU: {}", name.to_string_lossy());
    }
    Ok((pd, family))
}
