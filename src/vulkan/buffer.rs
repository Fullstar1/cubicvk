//! Explicit Vulkan buffer allocation and staging-to-device upload helpers.

use anyhow::Result;
use ash::vk;

use crate::vulkan::context::VkContext;

pub struct GpuBuffer {
    pub buffer: vk::Buffer,
    pub memory: vk::DeviceMemory,
}

impl GpuBuffer {
    pub fn new(
        ctx: &VkContext,
        size: vk::DeviceSize,
        usage: vk::BufferUsageFlags,
        mem_flags: vk::MemoryPropertyFlags,
    ) -> Result<Self> {
        let alloc_size = size.max(16);
        let info = vk::BufferCreateInfo::default()
            .size(alloc_size)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buffer = unsafe { ctx.device.create_buffer(&info, None)? };
        let req = unsafe { ctx.device.get_buffer_memory_requirements(buffer) };
        let mem_type = ctx.find_memory_type(req.memory_type_bits, mem_flags)?;
        let alloc = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(mem_type);
        let memory = unsafe { ctx.device.allocate_memory(&alloc, None)? };
        unsafe { ctx.device.bind_buffer_memory(buffer, memory, 0)? };

        Ok(Self { buffer, memory })
    }

    pub fn write_host(&self, ctx: &VkContext, data: &[u8]) -> Result<()> {
        if data.is_empty() {
            return Ok(());
        }
        unsafe {
            let ptr = ctx.device.map_memory(
                self.memory,
                0,
                data.len() as vk::DeviceSize,
                vk::MemoryMapFlags::empty(),
            )?;
            std::ptr::copy_nonoverlapping(data.as_ptr(), ptr as *mut u8, data.len());
            ctx.device.unmap_memory(self.memory);
        }
        Ok(())
    }

    /// Uploads raw bytes into fast `DEVICE_LOCAL` VRAM through a transient staging buffer.
    pub fn new_device_local(
        ctx: &VkContext,
        usage: vk::BufferUsageFlags,
        data: &[u8],
    ) -> Result<Self> {
        let size = data.len() as vk::DeviceSize;
        let staging = Self::new(
            ctx,
            size,
            vk::BufferUsageFlags::TRANSFER_SRC,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?;
        staging.write_host(ctx, data)?;

        let dst = Self::new(
            ctx,
            size,
            usage | vk::BufferUsageFlags::TRANSFER_DST,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )?;

        ctx.immediate_submit(|cmd| {
            let region = [vk::BufferCopy::default().size(size)];
            unsafe {
                ctx.device
                    .cmd_copy_buffer(cmd, staging.buffer, dst.buffer, &region);
            }
        })?;

        staging.destroy(ctx);
        Ok(dst)
    }

    pub fn destroy(self, ctx: &VkContext) {
        unsafe {
            ctx.device.destroy_buffer(self.buffer, None);
            ctx.device.free_memory(self.memory, None);
        }
    }
}
