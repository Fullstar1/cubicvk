//! Explicit Vulkan buffer allocation helpers.

use anyhow::{anyhow, Result};
use ash::vk;

use crate::vulkan::context::VkContext;

/// `HOST_VISIBLE | HOST_COHERENT`: CPU-writable memory that needs no explicit flushes.
pub fn host_coherent() -> vk::MemoryPropertyFlags {
    vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT
}

pub struct GpuBuffer {
    pub buffer: vk::Buffer,
    pub memory: vk::DeviceMemory,
}

impl GpuBuffer {
    /// Creates a buffer bound to the first memory type that matches one of `preferences`
    /// (tried in order). Partially created handles are released on failure.
    pub fn new(
        ctx: &VkContext,
        size: vk::DeviceSize,
        usage: vk::BufferUsageFlags,
        preferences: &[vk::MemoryPropertyFlags],
    ) -> Result<Self> {
        let info = vk::BufferCreateInfo::default()
            .size(size.max(16))
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buffer = unsafe { ctx.device.create_buffer(&info, None)? };
        let req = unsafe { ctx.device.get_buffer_memory_requirements(buffer) };

        let Some(mem_type) = preferences
            .iter()
            .find_map(|&flags| ctx.find_memory_type(req.memory_type_bits, flags).ok())
        else {
            unsafe { ctx.device.destroy_buffer(buffer, None) };
            return Err(anyhow!(
                "No compatible Vulkan memory type for {usage:?} buffer"
            ));
        };

        let alloc = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(mem_type);
        let memory = match unsafe { ctx.device.allocate_memory(&alloc, None) } {
            Ok(memory) => memory,
            Err(err) => {
                unsafe { ctx.device.destroy_buffer(buffer, None) };
                return Err(err.into());
            }
        };
        if let Err(err) = unsafe { ctx.device.bind_buffer_memory(buffer, memory, 0) } {
            unsafe {
                ctx.device.destroy_buffer(buffer, None);
                ctx.device.free_memory(memory, None);
            }
            return Err(err.into());
        }

        Ok(Self { buffer, memory })
    }

    /// Copies `data` into a host-visible, host-coherent buffer.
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
            std::ptr::copy_nonoverlapping(data.as_ptr(), ptr.cast::<u8>(), data.len());
            ctx.device.unmap_memory(self.memory);
        }
        Ok(())
    }

    /// Creates a buffer in host-visible memory and writes `data` straight into it.
    /// No staging copy, no queue submission and no `vkQueueWaitIdle`, so streaming chunk
    /// meshes never stalls the frame. Prefers `DEVICE_LOCAL | HOST_VISIBLE` memory
    /// (resizable BAR / unified memory) and falls back to plain host-visible memory.
    pub fn new_mapped_with_data(
        ctx: &VkContext,
        usage: vk::BufferUsageFlags,
        data: &[u8],
    ) -> Result<Self> {
        let preferences = [
            vk::MemoryPropertyFlags::DEVICE_LOCAL | host_coherent(),
            host_coherent(),
        ];
        let buffer = Self::new(ctx, data.len() as vk::DeviceSize, usage, &preferences)?;
        if let Err(err) = buffer.write_host(ctx, data) {
            buffer.destroy(ctx);
            return Err(err);
        }
        Ok(buffer)
    }

    pub fn destroy(self, ctx: &VkContext) {
        unsafe {
            ctx.device.destroy_buffer(self.buffer, None);
            ctx.device.free_memory(self.memory, None);
        }
    }
}
