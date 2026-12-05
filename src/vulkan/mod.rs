pub mod buffer;
pub mod context;
pub mod pipeline;
pub mod swapchain;
pub mod texture;

use std::collections::HashMap;
use std::mem::size_of;

use anyhow::Result;
use ash::vk;
use glam::{IVec3, Vec3};
use winit::window::Window;

use crate::player::{Frustum, Player};
use crate::vulkan::buffer::GpuBuffer;
use crate::vulkan::context::VkContext;
use crate::vulkan::pipeline::{LineVertex, Pipelines, VoxelPushConstants};
use crate::vulkan::swapchain::SwapchainBundle;
use crate::vulkan::texture::TextureArray;
use crate::world::chunk::{world_to_chunk, CHUNK_SIZE_I32};
use crate::world::mesher::ChunkMeshData;
use crate::world::raycast::RaycastHit;
use crate::world::CubicWorld;

const FRAMES_IN_FLIGHT: usize = 2;
const INITIAL_LINE_CAPACITY: usize = 8192;

struct ChunkGpuMesh {
    opaque: Option<(GpuBuffer, GpuBuffer, u32)>,
    trans: Option<(GpuBuffer, GpuBuffer, u32)>,
}

struct FrameSync {
    cmd: vk::CommandBuffer,
    image_available: vk::Semaphore,
    render_finished: vk::Semaphore,
    in_flight: vk::Fence,
    line_buf: GpuBuffer,
    line_cap: usize,
    deferred_free: Vec<GpuBuffer>,
}

pub struct VulkanRenderer {
    ctx: VkContext,
    swapchain: Option<SwapchainBundle>,
    textures: Option<TextureArray>,
    desc_layout: vk::DescriptorSetLayout,
    desc_pool: vk::DescriptorPool,
    desc_set: vk::DescriptorSet,
    pipelines: Option<Pipelines>,
    frames: Vec<FrameSync>,
    frame_idx: usize,
    chunk_meshes: HashMap<IVec3, ChunkGpuMesh>,
    needs_resize: bool,
    sun_dir: Vec3,
}

impl VulkanRenderer {
    pub fn new(window: &Window) -> Result<Self> {
        let ctx = VkContext::new(window)?;
        let size = window.inner_size();
        let swapchain = SwapchainBundle::create(&ctx, size.width.max(1), size.height.max(1), None)?;
        let textures = TextureArray::create_procedural(&ctx)?;

        let bindings = [vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT)];
        let desc_layout = unsafe {
            ctx.device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )?
        };

        let pool_sizes = [vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .descriptor_count(1)];
        let desc_pool = unsafe {
            ctx.device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .pool_sizes(&pool_sizes)
                    .max_sets(1),
                None,
            )?
        };

        let layouts = [desc_layout];
        let desc_set = unsafe {
            ctx.device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(desc_pool)
                    .set_layouts(&layouts),
            )?
        }[0];

        let img_info = [vk::DescriptorImageInfo::default()
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
            .image_view(textures.view)
            .sampler(textures.sampler)];
        let writes = [vk::WriteDescriptorSet::default()
            .dst_set(desc_set)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(&img_info)];
        unsafe { ctx.device.update_descriptor_sets(&writes, &[]) };

        let pipelines = Pipelines::create(&ctx, swapchain.render_pass, desc_layout)?;

        let cmd_alloc = vk::CommandBufferAllocateInfo::default()
            .command_pool(ctx.command_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(FRAMES_IN_FLIGHT as u32);
        let cmds = unsafe { ctx.device.allocate_command_buffers(&cmd_alloc)? };

        let mut frames = Vec::with_capacity(FRAMES_IN_FLIGHT);
        for cmd in cmds {
            let image_available = unsafe {
                ctx.device
                    .create_semaphore(&vk::SemaphoreCreateInfo::default(), None)?
            };
            let render_finished = unsafe {
                ctx.device
                    .create_semaphore(&vk::SemaphoreCreateInfo::default(), None)?
            };
            let in_flight = unsafe {
                ctx.device.create_fence(
                    &vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED),
                    None,
                )?
            };
            let line_buf = GpuBuffer::new(
                &ctx,
                (INITIAL_LINE_CAPACITY * size_of::<LineVertex>()) as vk::DeviceSize,
                vk::BufferUsageFlags::VERTEX_BUFFER,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )?;
            frames.push(FrameSync {
                cmd,
                image_available,
                render_finished,
                in_flight,
                line_buf,
                line_cap: INITIAL_LINE_CAPACITY,
                deferred_free: Vec::new(),
            });
        }

        Ok(Self {
            ctx,
            swapchain: Some(swapchain),
            textures: Some(textures),
            desc_layout,
            desc_pool,
            desc_set,
            pipelines: Some(pipelines),
            frames,
            frame_idx: 0,
            chunk_meshes: HashMap::new(),
            needs_resize: false,
            sun_dir: Vec3::new(0.56, 0.72, 0.41).normalize(),
        })
    }

    pub fn mark_resized(&mut self) {
        self.needs_resize = true;
    }

    pub fn active_gpu_chunks(&self) -> usize {
        self.chunk_meshes.len()
    }

    pub fn remove_chunk_mesh(&mut self, coord: IVec3) {
        if let Some(old) = self.chunk_meshes.remove(&coord) {
            let slot = &mut self.frames[self.frame_idx].deferred_free;
            if let Some((vb, ib, _)) = old.opaque {
                slot.push(vb);
                slot.push(ib);
            }
            if let Some((vb, ib, _)) = old.trans {
                slot.push(vb);
                slot.push(ib);
            }
        }
    }

    pub fn upload_chunk_mesh(&mut self, coord: IVec3, data: &ChunkMeshData) -> Result<()> {
        self.remove_chunk_mesh(coord);
        if data.is_empty() {
            return Ok(());
        }

        let opaque = if !data.opaque_indices.is_empty() {
            let vb = GpuBuffer::new_device_local(
                &self.ctx,
                vk::BufferUsageFlags::VERTEX_BUFFER,
                bytemuck::cast_slice(&data.opaque_vertices),
            )?;
            let ib = GpuBuffer::new_device_local(
                &self.ctx,
                vk::BufferUsageFlags::INDEX_BUFFER,
                bytemuck::cast_slice(&data.opaque_indices),
            )?;
            Some((vb, ib, data.opaque_indices.len() as u32))
        } else {
            None
        };

        let trans = if !data.trans_indices.is_empty() {
            let vb = GpuBuffer::new_device_local(
                &self.ctx,
                vk::BufferUsageFlags::VERTEX_BUFFER,
                bytemuck::cast_slice(&data.trans_vertices),
            )?;
            let ib = GpuBuffer::new_device_local(
                &self.ctx,
                vk::BufferUsageFlags::INDEX_BUFFER,
                bytemuck::cast_slice(&data.trans_indices),
            )?;
            Some((vb, ib, data.trans_indices.len() as u32))
        } else {
            None
        };

        self.chunk_meshes.insert(coord, ChunkGpuMesh { opaque, trans });
        Ok(())
    }

    fn recreate_swapchain(&mut self, width: u32, height: u32) -> Result<()> {
        if width == 0 || height == 0 {
            return Ok(());
        }
        unsafe { self.ctx.device.device_wait_idle()? };
        let rp = self.swapchain.as_ref().expect("swapchain active").render_pass;
        if let Some(mut old) = self.swapchain.take() {
            old.destroy_swapchain_only(&self.ctx);
        }
        self.swapchain = Some(SwapchainBundle::create(&self.ctx, width, height, Some(rp))?);
        self.needs_resize = false;
        Ok(())
    }

    pub fn render(
        &mut self,
        window: &Window,
        world: &CubicWorld,
        player: &Player,
        hit: Option<RaycastHit>,
        show_chunk_grid: bool,
    ) -> Result<()> {
        let win_size = window.inner_size();
        if win_size.width == 0 || win_size.height == 0 {
            return Ok(());
        }
        if self.needs_resize {
            self.recreate_swapchain(win_size.width, win_size.height)?;
        }

        let fence = self.frames[self.frame_idx].in_flight;
        unsafe {
            self.ctx
                .device
                .wait_for_fences(&[fence], true, u64::MAX)?;
        }

        // Safely release old per-chunk buffers after this frame's fence completes
        let to_free: Vec<GpuBuffer> = self.frames[self.frame_idx].deferred_free.drain(..).collect();
        for buf in to_free {
            buf.destroy(&self.ctx);
        }

        let sc_handle = self.swapchain.as_ref().expect("swapchain").swapchain;
        let image_available = self.frames[self.frame_idx].image_available;
        let acquire = unsafe {
            self.ctx
                .swapchain_loader
                .acquire_next_image(sc_handle, u64::MAX, image_available, vk::Fence::null())
        };

        let image_index = match acquire {
            Ok((idx, suboptimal)) => {
                if suboptimal {
                    self.needs_resize = true;
                }
                idx
            }
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                self.recreate_swapchain(win_size.width, win_size.height)?;
                return Ok(());
            }
            Err(e) => return Err(e.into()),
        };

        unsafe { self.ctx.device.reset_fences(&[fence])? };

        let extent = self.swapchain.as_ref().expect("swapchain").extent;
        let aspect = extent.width as f32 / extent.height.max(1) as f32;
        let vp = player.view_proj_vulkan(aspect);
        let frustum = Frustum::from_view_proj(vp);
        let eye = player.eye_pos();

        // Build dynamic 3D wireframe overlay lines (block selection, chunk grid, crosshair)
        let lines = build_overlay_lines(world, &self.chunk_meshes, player, hit, show_chunk_grid);
        if lines.len() > self.frames[self.frame_idx].line_cap {
            let new_cap = (lines.len() * 2).max(INITIAL_LINE_CAPACITY);
            let new_buf = GpuBuffer::new(
                &self.ctx,
                (new_cap * size_of::<LineVertex>()) as vk::DeviceSize,
                vk::BufferUsageFlags::VERTEX_BUFFER,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )?;
            let old_buf = std::mem::replace(&mut self.frames[self.frame_idx].line_buf, new_buf);
            old_buf.destroy(&self.ctx);
            self.frames[self.frame_idx].line_cap = new_cap;
        }
        if !lines.is_empty() {
            self.frames[self.frame_idx]
                .line_buf
                .write_host(&self.ctx, bytemuck::cast_slice(&lines))?;
        }

        let sc = self.swapchain.as_ref().expect("swapchain");
        let pipes = self.pipelines.as_ref().expect("pipelines");
        let cmd = self.frames[self.frame_idx].cmd;
        let line_buffer = self.frames[self.frame_idx].line_buf.buffer;

        unsafe {
            self.ctx
                .device
                .reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())?;
            self.ctx.device.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;

            // Bright alpine daylight clear color matching horizon atmospheric fog
            let clears = [
                vk::ClearValue {
                    color: vk::ClearColorValue {
                        float32: [0.58, 0.79, 0.97, 1.0],
                    },
                },
                vk::ClearValue {
                    depth_stencil: vk::ClearDepthStencilValue {
                        depth: 1.0,
                        stencil: 0,
                    },
                },
            ];
            let rp_begin = vk::RenderPassBeginInfo::default()
                .render_pass(sc.render_pass)
                .framebuffer(sc.framebuffers[image_index as usize])
                .render_area(vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent,
                })
                .clear_values(&clears);
            self.ctx
                .device
                .cmd_begin_render_pass(cmd, &rp_begin, vk::SubpassContents::INLINE);

            let viewports = [vk::Viewport {
                x: 0.0,
                y: 0.0,
                width: extent.width as f32,
                height: extent.height as f32,
                min_depth: 0.0,
                max_depth: 1.0,
            }];
            let scissors = [vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent,
            }];
            self.ctx.device.cmd_set_viewport(cmd, 0, &viewports);
            self.ctx.device.cmd_set_scissor(cmd, 0, &scissors);

            // Collect 3D frustum-culled visible cubic chunks
            let mut visible: Vec<(IVec3, f32)> = Vec::with_capacity(self.chunk_meshes.len());
            for &coord in self.chunk_meshes.keys() {
                let min = (coord * CHUNK_SIZE_I32).as_vec3();
                let max = min + Vec3::splat(CHUNK_SIZE_I32 as f32);
                if frustum.intersects_aabb(min, max) {
                    let center = min + Vec3::splat(8.0);
                    visible.push((coord, center.distance_squared(eye)));
                }
            }

            // Pass 1: Opaque voxels
            self.ctx
                .device
                .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipes.voxel_opaque);
            self.ctx.device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                pipes.voxel_layout,
                0,
                &[self.desc_set],
                &[],
            );
            let mut pc = VoxelPushConstants {
                view_proj: vp.to_cols_array_2d(),
                cam_pos_fog_start: [eye.x, eye.y, eye.z, 54.0],
                sun_dir_fog_end: [self.sun_dir.x, self.sun_dir.y, self.sun_dir.z, 86.0],
                params: [0.9, 0.0, 0.0, 0.0],
            };
            self.ctx.device.cmd_push_constants(
                cmd,
                pipes.voxel_layout,
                vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                0,
                bytemuck::bytes_of(&pc),
            );
            for &(coord, _) in &visible {
                if let Some((vb, ib, count)) = &self.chunk_meshes[&coord].opaque {
                    self.ctx
                        .device
                        .cmd_bind_vertex_buffers(cmd, 0, &[vb.buffer], &[0]);
                    self.ctx
                        .device
                        .cmd_bind_index_buffer(cmd, ib.buffer, 0, vk::IndexType::UINT32);
                    self.ctx.device.cmd_draw_indexed(cmd, *count, 1, 0, 0, 0);
                }
            }

            // Pass 2: Transparent glass voxels (sorted back-to-front by cube distance)
            visible.sort_by(|a, b| b.1.total_cmp(&a.1));
            self.ctx
                .device
                .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipes.voxel_trans);
            pc.params[0] = 0.02;
            self.ctx.device.cmd_push_constants(
                cmd,
                pipes.voxel_layout,
                vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                0,
                bytemuck::bytes_of(&pc),
            );
            for &(coord, _) in &visible {
                if let Some((vb, ib, count)) = &self.chunk_meshes[&coord].trans {
                    self.ctx
                        .device
                        .cmd_bind_vertex_buffers(cmd, 0, &[vb.buffer], &[0]);
                    self.ctx
                        .device
                        .cmd_bind_index_buffer(cmd, ib.buffer, 0, vk::IndexType::UINT32);
                    self.ctx.device.cmd_draw_indexed(cmd, *count, 1, 0, 0, 0);
                }
            }

            // Pass 3: Wireframe selection box, cubic chunk grid & minimal crosshair
            if !lines.is_empty() {
                self.ctx
                    .device
                    .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipes.line);
                let mat = vp.to_cols_array_2d();
                self.ctx.device.cmd_push_constants(
                    cmd,
                    pipes.line_layout,
                    vk::ShaderStageFlags::VERTEX,
                    0,
                    bytemuck::bytes_of(&mat),
                );
                self.ctx
                    .device
                    .cmd_bind_vertex_buffers(cmd, 0, &[line_buffer], &[0]);
                self.ctx
                    .device
                    .cmd_draw(cmd, lines.len() as u32, 1, 0, 0);
            }

            self.ctx.device.cmd_end_render_pass(cmd);
            self.ctx.device.end_command_buffer(cmd)?;

            let wait_sems = [image_available];
            let wait_stages = [vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT];
            let sig_sems = [self.frames[self.frame_idx].render_finished];
            let cmds = [cmd];
            let submit = [vk::SubmitInfo::default()
                .wait_semaphores(&wait_sems)
                .wait_dst_stage_mask(&wait_stages)
                .command_buffers(&cmds)
                .signal_semaphores(&sig_sems)];
            self.ctx.device.queue_submit(self.ctx.queue, &submit, fence)?;

            let swapchains = [sc.swapchain];
            let indices = [image_index];
            let present = vk::PresentInfoKHR::default()
                .wait_semaphores(&sig_sems)
                .swapchains(&swapchains)
                .image_indices(&indices);
            match self.ctx.swapchain_loader.queue_present(self.ctx.queue, &present) {
                Ok(suboptimal) if suboptimal => self.needs_resize = true,
                Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => self.needs_resize = true,
                Err(e) => return Err(e.into()),
                Ok(_) => {}
            }
        }

        self.frame_idx = (self.frame_idx + 1) % FRAMES_IN_FLIGHT;
        Ok(())
    }
}

impl Drop for VulkanRenderer {
    fn drop(&mut self) {
        unsafe {
            let _ = self.ctx.device.device_wait_idle();
        }
        for (_, mesh) in self.chunk_meshes.drain() {
            if let Some((vb, ib, _)) = mesh.opaque {
                vb.destroy(&self.ctx);
                ib.destroy(&self.ctx);
            }
            if let Some((vb, ib, _)) = mesh.trans {
                vb.destroy(&self.ctx);
                ib.destroy(&self.ctx);
            }
        }
        for f in self.frames.drain(..) {
            for b in f.deferred_free {
                b.destroy(&self.ctx);
            }
            f.line_buf.destroy(&self.ctx);
            unsafe {
                self.ctx.device.destroy_semaphore(f.image_available, None);
                self.ctx.device.destroy_semaphore(f.render_finished, None);
                self.ctx.device.destroy_fence(f.in_flight, None);
            }
        }
        if let Some(pipes) = self.pipelines.take() {
            pipes.destroy(&self.ctx);
        }
        unsafe {
            self.ctx.device.destroy_descriptor_pool(self.desc_pool, None);
            self.ctx
                .device
                .destroy_descriptor_set_layout(self.desc_layout, None);
        }
        if let Some(tex) = self.textures.take() {
            tex.destroy(&self.ctx);
        }
        if let Some(sc) = self.swapchain.take() {
            sc.destroy_all(&self.ctx);
        }
    }
}

fn push_box(out: &mut Vec<LineVertex>, min: Vec3, max: Vec3, color: [f32; 4]) {
    let mut seg = |a: Vec3, b: Vec3| {
        out.push(LineVertex { pos: a.to_array(), color });
        out.push(LineVertex { pos: b.to_array(), color });
    };
    let (x0, y0, z0) = (min.x, min.y, min.z);
    let (x1, y1, z1) = (max.x, max.y, max.z);
    seg(Vec3::new(x0, y0, z0), Vec3::new(x1, y0, z0));
    seg(Vec3::new(x1, y0, z0), Vec3::new(x1, y0, z1));
    seg(Vec3::new(x1, y0, z1), Vec3::new(x0, y0, z1));
    seg(Vec3::new(x0, y0, z1), Vec3::new(x0, y0, z0));

    seg(Vec3::new(x0, y1, z0), Vec3::new(x1, y1, z0));
    seg(Vec3::new(x1, y1, z0), Vec3::new(x1, y1, z1));
    seg(Vec3::new(x1, y1, z1), Vec3::new(x0, y1, z1));
    seg(Vec3::new(x0, y1, z1), Vec3::new(x0, y1, z0));

    seg(Vec3::new(x0, y0, z0), Vec3::new(x0, y1, z0));
    seg(Vec3::new(x1, y0, z0), Vec3::new(x1, y1, z0));
    seg(Vec3::new(x1, y0, z1), Vec3::new(x1, y1, z1));
    seg(Vec3::new(x0, y0, z1), Vec3::new(x0, y1, z1));
}

fn build_overlay_lines(
    world: &CubicWorld,
    gpu_meshes: &HashMap<IVec3, ChunkGpuMesh>,
    player: &Player,
    hit: Option<RaycastHit>,
    show_grid: bool,
) -> Vec<LineVertex> {
    let mut lines = Vec::with_capacity(256);

    // Targeted block wireframe + orange placement preview outline
    if let Some(h) = hit {
        let b = h.block.as_vec3();
        push_box(
            &mut lines,
            b - Vec3::splat(0.004),
            b + Vec3::splat(1.004),
            [0.06, 0.09, 0.14, 0.9],
        );
        let p = (h.block + h.normal).as_vec3();
        push_box(
            &mut lines,
            p + Vec3::splat(0.04),
            p + Vec3::splat(0.96),
            [1.0, 0.54, 0.18, 0.36],
        );
    }

    // Toggleable [G] 16x16x16 cubic chunk wireframe grid with orange remesh flashes
    if show_grid {
        let pc = world_to_chunk(player.eye_pos().floor().as_ivec3());
        for (&coord, chunk) in &world.chunks {
            let d = (coord - pc).abs();
            if d.x > 2 || d.y > 2 || d.z > 2 {
                continue;
            }
            let min = (coord * CHUNK_SIZE_I32).as_vec3();
            let max = min + Vec3::splat(CHUNK_SIZE_I32 as f32);
            if chunk.remesh_flash > 0.0 {
                let t = (chunk.remesh_flash / 0.65).min(1.0);
                push_box(
                    &mut lines,
                    min + Vec3::splat(0.03),
                    max - Vec3::splat(0.03),
                    [1.0, 0.45, 0.08, 0.95 * t],
                );
            } else if gpu_meshes.contains_key(&coord) {
                let col = if coord == pc {
                    [0.12, 0.92, 0.64, 0.78]
                } else if coord.y > 0 {
                    [0.24, 0.78, 1.0, 0.68]
                } else if coord.y < 0 {
                    [0.45, 0.62, 0.92, 0.38]
                } else {
                    [0.16, 0.80, 0.54, 0.42]
                };
                push_box(&mut lines, min + Vec3::splat(0.015), max - Vec3::splat(0.015), col);
            }
        }
    }

    // Minimal crisp center crosshair projected right in front of the near plane
    let fwd = player.look_dir();
    let right = fwd.cross(Vec3::Y).normalize_or_zero();
    let up = right.cross(fwd).normalize_or_zero();
    let center = player.eye_pos() + fwd * 0.16;
    let arm = 0.0042;
    let col = [1.0, 1.0, 1.0, 0.92];
    lines.push(LineVertex { pos: (center - right * arm).to_array(), color: col });
    lines.push(LineVertex { pos: (center + right * arm).to_array(), color: col });
    lines.push(LineVertex { pos: (center - up * arm).to_array(), color: col });
    lines.push(LineVertex { pos: (center + up * arm).to_array(), color: col });

    lines
}
