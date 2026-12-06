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
use crate::prototype::BlockRegistry;
use crate::ui::{HudVertex, UiFrame};
use crate::vulkan::buffer::{host_coherent, GpuBuffer};
use crate::vulkan::context::VkContext;
use crate::vulkan::pipeline::{LineVertex, Pipelines, VoxelPushConstants};
use crate::vulkan::swapchain::{create_render_pass, SurfaceFormats, SwapchainBundle};
use crate::vulkan::texture::{sun_layer, TextureArray, UiTextures};
use crate::world::chunk::{world_to_chunk, CHUNK_SIZE_I32};
use crate::world::mesher::{ChunkMeshData, VoxelVertex, SUN_DIR};
use crate::world::raycast::RaycastHit;
use crate::world::shape::{outline_edges, shape_boxes};
use crate::world::CubicWorld;

const FRAMES_IN_FLIGHT: usize = 2;
const INITIAL_LINE_CAPACITY: usize = 8192;
const INITIAL_HUD_CAPACITY: usize = 4096;
const INITIAL_REMOTE_CAPACITY: usize = 4096;

/// Vertex buffer, index buffer, index count.
type MeshBuffers = (GpuBuffer, GpuBuffer, u32);

struct ChunkGpuMesh {
    opaque: Option<MeshBuffers>,
    trans: Option<MeshBuffers>,
}

struct FrameSync {
    cmd: vk::CommandBuffer,
    image_available: vk::Semaphore,
    in_flight: vk::Fence,
    line_buf: GpuBuffer,
    line_cap: usize,
    hud_buf: GpuBuffer,
    hud_cap: usize,
    /// This slot's remote-rig + hand-viewmodel vertices; written only after the
    /// slot's fence, so a frame still in flight never reads a buffer being rewritten.
    remote_buf: GpuBuffer,
    remote_cap: usize,
    /// Buffers the GPU may still read until this slot's fence signals.
    deferred_free: Vec<GpuBuffer>,
}

pub struct VulkanRenderer {
    ctx: VkContext,
    formats: SurfaceFormats,
    render_pass: vk::RenderPass,
    swapchain: Option<SwapchainBundle>,
    /// One per swapchain image (not per frame in flight): a present operation may still be
    /// waiting on it until that same image is acquired again.
    render_finished: Vec<vk::Semaphore>,
    textures: Option<TextureArray>,
    desc_layout: vk::DescriptorSetLayout,
    desc_pool: vk::DescriptorPool,
    desc_set: vk::DescriptorSet,
    pipelines: Option<Pipelines>,
    frames: Vec<FrameSync>,
    frame_idx: usize,
    chunk_meshes: HashMap<IVec3, ChunkGpuMesh>,
    /// Staged by `update_remote_players` each tick, copied into the render's frame
    /// slot after that slot's fence; `remote_ranges` is the per-player
    /// `[first, count)` slice into the slot's buffer.
    pending_remote: Vec<VoxelVertex>,
    pending_remote_ranges: Vec<(u32, u32)>,
    remote_ranges: Vec<(u32, u32)>,
    needs_resize: bool,
    /// Present mode: `true` = V-Sync (FIFO), `false` = IMMEDIATE/MAILBOX.
    vsync: bool,
    /// Shadow quality: 0 = none (no directional sun term), 1 = simple,
    /// 2 = soft. The cast shadows themselves are baked into the vertex light.
    shadow_quality: u8,
    sun_dir: Vec3,
    /// Texture-array layer of the procedural sun disc (push-constant `params.w`).
    sun_layer: u32,
    /// Chunk render distance: stretches the fog band and the far plane so the
    /// horizon always ends inside the fog instead of a clipped straight line.
    render_distance: i32,
}

fn create_semaphores(ctx: &VkContext, count: usize) -> Result<Vec<vk::Semaphore>> {
    let info = vk::SemaphoreCreateInfo::default();
    let mut semaphores = Vec::with_capacity(count);
    for _ in 0..count {
        semaphores.push(unsafe { ctx.device.create_semaphore(&info, None)? });
    }
    Ok(semaphores)
}

fn upload_pair(
    ctx: &VkContext,
    vertices: &[VoxelVertex],
    indices: &[u32],
) -> Result<Option<MeshBuffers>> {
    if indices.is_empty() {
        return Ok(None);
    }
    let vb = GpuBuffer::new_mapped_with_data(
        ctx,
        vk::BufferUsageFlags::VERTEX_BUFFER,
        bytemuck::cast_slice(vertices),
    )?;
    match GpuBuffer::new_mapped_with_data(
        ctx,
        vk::BufferUsageFlags::INDEX_BUFFER,
        bytemuck::cast_slice(indices),
    ) {
        Ok(ib) => Ok(Some((vb, ib, indices.len() as u32))),
        Err(err) => {
            vb.destroy(ctx);
            Err(err)
        }
    }
}

impl VulkanRenderer {
    pub fn new(window: &Window, registry: &BlockRegistry) -> Result<Self> {
        let ctx = VkContext::new(window)?;
        let formats = SurfaceFormats::choose(&ctx)?;
        let render_pass = create_render_pass(&ctx, &formats)?;

        // A minimized window has no drawable surface yet; render() retries until it does.
        let size = window.inner_size();
        let swapchain =
            SwapchainBundle::create(&ctx, size.width, size.height, render_pass, &formats, true)
                .ok();
        let needs_resize = swapchain.is_none();
        let render_finished = match &swapchain {
            Some(sc) => create_semaphores(&ctx, sc.image_views.len())?,
            None => Vec::new(),
        };

        let ui_textures = UiTextures::load();
        let textures = TextureArray::create_procedural(&ctx, registry, &ui_textures)?;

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

        let pipelines = Pipelines::create(&ctx, render_pass, desc_layout)?;

        let cmd_alloc = vk::CommandBufferAllocateInfo::default()
            .command_pool(ctx.command_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(FRAMES_IN_FLIGHT as u32);
        let cmds = unsafe { ctx.device.allocate_command_buffers(&cmd_alloc)? };

        let mut frames = Vec::with_capacity(FRAMES_IN_FLIGHT);
        for cmd in cmds {
            let image_available = create_semaphores(&ctx, 1)?[0];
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
                &[host_coherent()],
            )?;
            let hud_buf = GpuBuffer::new(
                &ctx,
                (INITIAL_HUD_CAPACITY * size_of::<HudVertex>()) as vk::DeviceSize,
                vk::BufferUsageFlags::VERTEX_BUFFER,
                &[host_coherent()],
            )?;
            let remote_buf = GpuBuffer::new(
                &ctx,
                (INITIAL_REMOTE_CAPACITY * size_of::<VoxelVertex>()) as vk::DeviceSize,
                vk::BufferUsageFlags::VERTEX_BUFFER,
                &[host_coherent()],
            )?;
            frames.push(FrameSync {
                cmd,
                image_available,
                in_flight,
                line_buf,
                line_cap: INITIAL_LINE_CAPACITY,
                hud_buf,
                hud_cap: INITIAL_HUD_CAPACITY,
                remote_buf,
                remote_cap: INITIAL_REMOTE_CAPACITY,
                deferred_free: Vec::new(),
            });
        }

        Ok(Self {
            ctx,
            formats,
            render_pass,
            swapchain,
            render_finished,
            textures: Some(textures),
            desc_layout,
            desc_pool,
            desc_set,
            pipelines: Some(pipelines),
            frames,
            frame_idx: 0,
            chunk_meshes: HashMap::new(),
            pending_remote: Vec::new(),
            pending_remote_ranges: Vec::new(),
            remote_ranges: Vec::new(),
            needs_resize,
            vsync: true,
            shadow_quality: 2,
            sun_dir: SUN_DIR,
            sun_layer: sun_layer(registry),
            render_distance: 5,
        })
    }

    /// Stage this frame's remote-player rigs and hand viewmodel (world-space quads,
    /// no index buffer). The render copies them into its own frame slot's buffer
    /// after waiting that slot's fence, so frames in flight never race the CPU.
    /// Called by the game each fixed tick.
    pub fn update_remote_players(
        &mut self,
        vertices: &[VoxelVertex],
        ranges: &[(u32, u32)],
    ) -> Result<()> {
        self.pending_remote.clear();
        self.pending_remote.extend_from_slice(vertices);
        self.pending_remote_ranges.clear();
        self.pending_remote_ranges.extend_from_slice(ranges);
        Ok(())
    }

    pub fn mark_resized(&mut self) {
        self.needs_resize = true;
    }

    /// Applies the V-Sync toggle: the next swapchain recreation picks the
    /// matching present mode.
    pub fn set_vsync(&mut self, vsync: bool) {
        if self.vsync != vsync {
            self.vsync = vsync;
            self.needs_resize = true;
        }
    }

    /// Applies the shadow quality stop (0 none / 1 simple / 2 soft): the
    /// baked vertex light already carries the cast shadows; `params.y` gates
    /// the shader's directional sun term and `params.z` reports the stop.
    pub fn set_shadow_quality(&mut self, shadow_quality: u8) {
        self.shadow_quality = shadow_quality.min(2);
    }

    /// Fog band `[start, end]` for the current render distance: the white
    /// wall sits exactly at the edge of the loaded chunks, never closer.
    fn fog_range(&self) -> (f32, f32) {
        let end = self.render_distance.max(2) as f32 * 16.0 * 0.98;
        (end * 0.6, end)
    }

    /// Draw distance: just past the fog end, so geometry clipped by the far
    /// plane is already fully fogged and the cut is invisible.
    fn far_plane(&self) -> f32 {
        self.fog_range().1 + 48.0
    }

    /// Public fog end (the sun billboard anchors just beyond it, inside the
    /// far plane): the game places the sky quad with this.
    pub fn fog_end(&self) -> f32 {
        self.fog_range().1
    }

    /// The chunk render distance (2-64) the fog and far plane follow.
    pub fn set_render_distance(&mut self, render_distance: i32) {
        self.render_distance = render_distance.clamp(2, 64);
    }

    /// Texture-array layers of the optional interface skins, or `None` when
    /// neither `ui/panel.png` nor `ui/button.png` is present.
    pub fn ui_layers(&self) -> Option<crate::ui::UiLayerIds> {
        let tex = self.textures.as_ref()?;
        if tex.ui_panel.is_none() && tex.ui_button.is_none() {
            return None;
        }
        Some(crate::ui::UiLayerIds {
            panel: tex.ui_panel.map(|layer| layer as f32),
            button: tex.ui_button.map(|layer| layer as f32),
        })
    }

    pub fn active_gpu_chunks(&self) -> usize {
        self.chunk_meshes.len()
    }

    pub fn remove_chunk_mesh(&mut self, coord: IVec3) {
        let Some(old) = self.chunk_meshes.remove(&coord) else {
            return;
        };
        // The most recent submission may still be reading these buffers. Park them on that
        // submission's slot: its fence signals only once that submission (and every earlier
        // one on this queue) has completed.
        let slot = (self.frame_idx + FRAMES_IN_FLIGHT - 1) % FRAMES_IN_FLIGHT;
        let parked = &mut self.frames[slot].deferred_free;
        for (vb, ib, _) in [old.opaque, old.trans].into_iter().flatten() {
            parked.push(vb);
            parked.push(ib);
        }
    }

    pub fn upload_chunk_mesh(&mut self, coord: IVec3, data: &ChunkMeshData) -> Result<()> {
        self.remove_chunk_mesh(coord);
        if data.is_empty() {
            // Empty sky cubes and sealed stone cubes own no GPU memory at all.
            return Ok(());
        }
        let opaque = upload_pair(&self.ctx, &data.opaque_vertices, &data.opaque_indices)?;
        let trans = match upload_pair(&self.ctx, &data.trans_vertices, &data.trans_indices) {
            Ok(trans) => trans,
            Err(err) => {
                if let Some((vb, ib, _)) = opaque {
                    vb.destroy(&self.ctx);
                    ib.destroy(&self.ctx);
                }
                return Err(err);
            }
        };
        self.chunk_meshes
            .insert(coord, ChunkGpuMesh { opaque, trans });
        Ok(())
    }

    fn recreate_swapchain(&mut self, width: u32, height: u32) -> Result<()> {
        unsafe { self.ctx.device.device_wait_idle()? };
        if let Some(old) = self.swapchain.take() {
            old.destroy(&self.ctx);
        }
        let sc = SwapchainBundle::create(
            &self.ctx,
            width,
            height,
            self.render_pass,
            &self.formats,
            self.vsync,
        )?;
        if sc.image_views.len() != self.render_finished.len() {
            for sem in self.render_finished.drain(..) {
                unsafe { self.ctx.device.destroy_semaphore(sem, None) };
            }
            self.render_finished = create_semaphores(&self.ctx, sc.image_views.len())?;
        }
        self.swapchain = Some(sc);
        self.needs_resize = false;
        Ok(())
    }

    fn ensure_line_capacity(&mut self, frame: usize, needed: usize) -> Result<()> {
        if needed <= self.frames[frame].line_cap {
            return Ok(());
        }
        let capacity = needed.next_power_of_two().max(INITIAL_LINE_CAPACITY);
        let buffer = GpuBuffer::new(
            &self.ctx,
            (capacity * size_of::<LineVertex>()) as vk::DeviceSize,
            vk::BufferUsageFlags::VERTEX_BUFFER,
            &[host_coherent()],
        )?;
        // Safe to destroy immediately: this slot's fence was waited on in render().
        let old = std::mem::replace(&mut self.frames[frame].line_buf, buffer);
        old.destroy(&self.ctx);
        self.frames[frame].line_cap = capacity;
        Ok(())
    }

    fn ensure_hud_capacity(&mut self, frame: usize, needed: usize) -> Result<()> {
        if needed <= self.frames[frame].hud_cap {
            return Ok(());
        }
        let capacity = needed.next_power_of_two();
        let buffer = GpuBuffer::new(
            &self.ctx,
            (capacity * size_of::<HudVertex>()) as vk::DeviceSize,
            vk::BufferUsageFlags::VERTEX_BUFFER,
            &[host_coherent()],
        )?;
        // The frame-slot fence was waited on before this method is called.
        let old = std::mem::replace(&mut self.frames[frame].hud_buf, buffer);
        old.destroy(&self.ctx);
        self.frames[frame].hud_cap = capacity;
        Ok(())
    }

    fn ensure_remote_capacity(&mut self, frame: usize, needed: usize) -> Result<()> {
        if needed <= self.frames[frame].remote_cap {
            return Ok(());
        }
        let capacity = needed.next_power_of_two().max(INITIAL_REMOTE_CAPACITY);
        let buffer = GpuBuffer::new(
            &self.ctx,
            (capacity * size_of::<VoxelVertex>()) as vk::DeviceSize,
            vk::BufferUsageFlags::VERTEX_BUFFER,
            &[host_coherent()],
        )?;
        // The frame-slot fence was waited on before this method is called.
        let old = std::mem::replace(&mut self.frames[frame].remote_buf, buffer);
        old.destroy(&self.ctx);
        self.frames[frame].remote_cap = capacity;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn render(
        &mut self,
        window: &Window,
        world: &CubicWorld,
        player: &Player,
        hit: Option<RaycastHit>,
        show_chunk_grid: bool,
        hud: &UiFrame,
    ) -> Result<()> {
        let size = window.inner_size();
        if size.width == 0 || size.height == 0 {
            return Ok(()); // minimized
        }
        if self.needs_resize || self.swapchain.is_none() {
            if let Err(err) = self.recreate_swapchain(size.width, size.height) {
                log::debug!("Swapchain not ready yet: {err:#}");
                return Ok(());
            }
        }

        let frame = self.frame_idx;
        let fence = self.frames[frame].in_flight;
        unsafe {
            self.ctx.device.wait_for_fences(&[fence], true, u64::MAX)?;
        }

        // Nothing parked on this slot is referenced by pending GPU work any more.
        for buf in std::mem::take(&mut self.frames[frame].deferred_free) {
            buf.destroy(&self.ctx);
        }

        let Some((swapchain, extent)) = self.swapchain.as_ref().map(|sc| (sc.swapchain, sc.extent))
        else {
            return Ok(());
        };
        let image_available = self.frames[frame].image_available;
        let acquired = unsafe {
            self.ctx.swapchain_loader.acquire_next_image(
                swapchain,
                u64::MAX,
                image_available,
                vk::Fence::null(),
            )
        };
        let image_index = match acquired {
            Ok((index, suboptimal)) => {
                if suboptimal {
                    self.needs_resize = true;
                }
                index
            }
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                self.needs_resize = true;
                return Ok(());
            }
            Err(err) => return Err(err.into()),
        };

        let aspect = extent.width as f32 / extent.height.max(1) as f32;
        let view_proj = player.view_proj_vulkan(aspect, self.far_plane());
        let frustum = Frustum::from_view_proj(view_proj);
        let eye = player.eye_pos();

        let lines = build_overlay_lines(world, &self.chunk_meshes, player, hit, show_chunk_grid);
        self.ensure_line_capacity(frame, lines.len())?;
        if !lines.is_empty() {
            self.frames[frame]
                .line_buf
                .write_host(&self.ctx, bytemuck::cast_slice(&lines))?;
        }
        self.ensure_hud_capacity(frame, hud.vertices.len())?;
        if !hud.vertices.is_empty() {
            self.frames[frame]
                .hud_buf
                .write_host(&self.ctx, bytemuck::cast_slice(&hud.vertices))?;
        }
        // Remote rigs + hand viewmodel go into this slot's own buffer, after the
        // fence wait above: a previous frame still in flight never sees a rewrite.
        let remote_len = self.pending_remote.len();
        self.ensure_remote_capacity(frame, remote_len)?;
        if remote_len > 0 {
            self.frames[frame]
                .remote_buf
                .write_host(&self.ctx, bytemuck::cast_slice(&self.pending_remote))?;
        }
        self.remote_ranges = std::mem::take(&mut self.pending_remote_ranges);

        // 3D frustum-culled cubic chunks, nearest first (front-to-back helps early-Z).
        let mut visible: Vec<(IVec3, f32)> = self
            .chunk_meshes
            .keys()
            .filter_map(|&coord| {
                let min = (coord * CHUNK_SIZE_I32).as_vec3();
                let max = min + Vec3::splat(CHUNK_SIZE_I32 as f32);
                frustum
                    .intersects_aabb(min, max)
                    .then(|| (coord, (min + Vec3::splat(8.0)).distance_squared(eye)))
            })
            .collect();
        visible.sort_by(|a, b| a.1.total_cmp(&b.1));

        let cmd = self.frames[frame].cmd;
        let line_buffer = self.frames[frame].line_buf.buffer;
        let hud_buffer = self.frames[frame].hud_buf.buffer;
        let render_finished = self.render_finished[image_index as usize];
        let framebuffer = self
            .swapchain
            .as_ref()
            .map(|sc| sc.framebuffers[image_index as usize])
            .expect("swapchain checked above");
        let pipes = self
            .pipelines
            .as_ref()
            .expect("pipelines are created in new()");
        let device = &self.ctx.device;
        let stages = vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT;

        unsafe {
            device.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())?;
            device.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;

            // Bright alpine daylight clear color matching the horizon fog.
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
            let full_rect = vk::Rect2D {
                offset: vk::Offset2D::default(),
                extent,
            };
            let rp_begin = vk::RenderPassBeginInfo::default()
                .render_pass(self.render_pass)
                .framebuffer(framebuffer)
                .render_area(full_rect)
                .clear_values(&clears);
            device.cmd_begin_render_pass(cmd, &rp_begin, vk::SubpassContents::INLINE);
            device.cmd_set_viewport(
                cmd,
                0,
                &[vk::Viewport {
                    x: 0.0,
                    y: 0.0,
                    width: extent.width as f32,
                    height: extent.height as f32,
                    min_depth: 0.0,
                    max_depth: 1.0,
                }],
            );
            device.cmd_set_scissor(cmd, 0, &[full_rect]);

            // Pass 1: opaque voxels.
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipes.voxel_opaque);
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                pipes.voxel_layout,
                0,
                &[self.desc_set],
                &[],
            );
            let (fog_start, fog_end) = self.fog_range();
            let mut pc = VoxelPushConstants {
                view_proj: view_proj.to_cols_array_2d(),
                cam_pos_fog_start: [eye.x, eye.y, eye.z, fog_start],
                sun_dir_fog_end: [self.sun_dir.x, self.sun_dir.y, self.sun_dir.z, fog_end],
                params: [
                    0.9,
                    if self.shadow_quality >= 1 { 1.0 } else { 0.0 },
                    self.shadow_quality as f32,
                    self.sun_layer as f32,
                ],
            };
            device.cmd_push_constants(cmd, pipes.voxel_layout, stages, 0, bytemuck::bytes_of(&pc));
            for (coord, _) in &visible {
                if let Some((vb, ib, count)) = &self.chunk_meshes[coord].opaque {
                    device.cmd_bind_vertex_buffers(cmd, 0, &[vb.buffer], &[0]);
                    device.cmd_bind_index_buffer(cmd, ib.buffer, 0, vk::IndexType::UINT32);
                    device.cmd_draw_indexed(cmd, *count, 1, 0, 0, 0);
                }
            }

            // Remote players: world-space rig quads through the same opaque voxel
            // pipeline (their vertices already carry the world position).
            if !self.remote_ranges.is_empty() {
                let buf = &self.frames[frame].remote_buf;
                device.cmd_bind_vertex_buffers(cmd, 0, &[buf.buffer], &[0]);
                for (first, count) in &self.remote_ranges {
                    device.cmd_draw(cmd, *count, 1, *first, 0);
                }
            }

            // Pass 2: glass, back-to-front.
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipes.voxel_trans);
            // Alpha-test cutoff: glass centres (alpha ~0.19) discard and stay see-
            // through, frames/bevels (>=0.9) draw with correct depth ordering.
            pc.params[0] = 0.5;
            device.cmd_push_constants(cmd, pipes.voxel_layout, stages, 0, bytemuck::bytes_of(&pc));
            for (coord, _) in visible.iter().rev() {
                if let Some((vb, ib, count)) = &self.chunk_meshes[coord].trans {
                    device.cmd_bind_vertex_buffers(cmd, 0, &[vb.buffer], &[0]);
                    device.cmd_bind_index_buffer(cmd, ib.buffer, 0, vk::IndexType::UINT32);
                    device.cmd_draw_indexed(cmd, *count, 1, 0, 0, 0);
                }
            }

            // Pass 3: selection box and the 16x16x16 chunk grid.
            if !lines.is_empty() {
                device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipes.line);
                let matrix = view_proj.to_cols_array_2d();
                device.cmd_push_constants(
                    cmd,
                    pipes.line_layout,
                    vk::ShaderStageFlags::VERTEX,
                    0,
                    bytemuck::bytes_of(&matrix),
                );
                device.cmd_bind_vertex_buffers(cmd, 0, &[line_buffer], &[0]);
                device.cmd_draw(cmd, lines.len() as u32, 1, 0, 0);
            }

            // Pass 4: one depth-free draw for the entire HUD (panels, glyphs, hotbar).
            if !hud.vertices.is_empty() {
                device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipes.hud);
                // Hotbar icons sample the block texture array through the same set as the world.
                device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    pipes.hud_layout,
                    0,
                    &[self.desc_set],
                    &[],
                );
                let resolution = [extent.width as f32, extent.height as f32];
                device.cmd_push_constants(
                    cmd,
                    pipes.hud_layout,
                    vk::ShaderStageFlags::VERTEX,
                    0,
                    bytemuck::bytes_of(&resolution),
                );
                device.cmd_bind_vertex_buffers(cmd, 0, &[hud_buffer], &[0]);
                device.cmd_draw(cmd, hud.vertices.len() as u32, 1, 0, 0);
            }

            device.cmd_end_render_pass(cmd);
            device.end_command_buffer(cmd)?;

            // Reset the fence only right before the submit that will signal it again, so an
            // early error return can never leave it unsignaled (which would deadlock).
            device.reset_fences(&[fence])?;
            let wait_semaphores = [image_available];
            let wait_stages = [vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT];
            let signal_semaphores = [render_finished];
            let cmds = [cmd];
            let submit = [vk::SubmitInfo::default()
                .wait_semaphores(&wait_semaphores)
                .wait_dst_stage_mask(&wait_stages)
                .command_buffers(&cmds)
                .signal_semaphores(&signal_semaphores)];
            device.queue_submit(self.ctx.queue, &submit, fence)?;

            let swapchains = [swapchain];
            let indices = [image_index];
            let present = vk::PresentInfoKHR::default()
                .wait_semaphores(&signal_semaphores)
                .swapchains(&swapchains)
                .image_indices(&indices);
            match self
                .ctx
                .swapchain_loader
                .queue_present(self.ctx.queue, &present)
            {
                Ok(false) => {}
                Ok(true) | Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => self.needs_resize = true,
                Err(err) => return Err(err.into()),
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
            for (vb, ib, _) in [mesh.opaque, mesh.trans].into_iter().flatten() {
                vb.destroy(&self.ctx);
                ib.destroy(&self.ctx);
            }
        }
        for frame in self.frames.drain(..) {
            for buf in frame.deferred_free {
                buf.destroy(&self.ctx);
            }
            frame.line_buf.destroy(&self.ctx);
            frame.hud_buf.destroy(&self.ctx);
            frame.remote_buf.destroy(&self.ctx);
            unsafe {
                self.ctx
                    .device
                    .destroy_semaphore(frame.image_available, None);
                self.ctx.device.destroy_fence(frame.in_flight, None);
            }
        }
        for sem in self.render_finished.drain(..) {
            unsafe { self.ctx.device.destroy_semaphore(sem, None) };
        }
        if let Some(pipes) = self.pipelines.take() {
            pipes.destroy(&self.ctx);
        }
        unsafe {
            self.ctx
                .device
                .destroy_descriptor_pool(self.desc_pool, None);
            self.ctx
                .device
                .destroy_descriptor_set_layout(self.desc_layout, None);
        }
        if let Some(tex) = self.textures.take() {
            tex.destroy(&self.ctx);
        }
        if let Some(sc) = self.swapchain.take() {
            sc.destroy(&self.ctx);
        }
        unsafe {
            self.ctx.device.destroy_render_pass(self.render_pass, None);
        }
    }
}

fn push_box(out: &mut Vec<LineVertex>, min: Vec3, max: Vec3, color: [f32; 4]) {
    let mut seg = |a: Vec3, b: Vec3| {
        out.push(LineVertex {
            pos: a.to_array(),
            color,
        });
        out.push(LineVertex {
            pos: b.to_array(),
            color,
        });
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

    // Targeted block wireframe: the visible edges of the shape's boxes — one
    // connected outline that follows the real profile (a stair outlines its
    // steps, not a smooth wedge). The orange "ghost block" preview is gone
    // by request.
    if let Some(h) = hit {
        let origin = h.block.as_vec3();
        let target_id = world.get_block(h.block);
        let target_proto = world.registry.get(target_id);
        let boxes: Vec<_> = shape_boxes(target_proto.shape, world.get_data(h.block))
            .into_iter()
            .flatten()
            .collect();
        let edges = outline_edges(boxes.iter().copied());
        // Outset every outline vertex away from the shape's centre so the lines never
        // z-fight the faces they outline.
        let mut centre = [0.0f32; 3];
        for b in &boxes {
            for axis in 0..3 {
                centre[axis] += (b.min[axis] + b.max[axis]) * 0.5;
            }
        }
        if !boxes.is_empty() {
            let inv = 1.0 / boxes.len() as f32;
            for c in centre.iter_mut() {
                *c *= inv;
            }
        }
        for (a, b) in edges {
            for p in [a, b] {
                let d = [p[0] - centre[0], p[1] - centre[1], p[2] - centre[2]];
                let len = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt().max(1e-6);
                let pos = origin
                    + Vec3::new(
                        p[0] + d[0] / len * 0.004,
                        p[1] + d[1] / len * 0.004,
                        p[2] + d[2] / len * 0.004,
                    );
                lines.push(LineVertex {
                    pos: pos.to_array(),
                    color: [0.06, 0.09, 0.14, 0.9],
                });
            }
        }
    }

    // [G] 16x16x16 cubic chunk wireframe grid with orange remesh flashes.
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
                push_box(
                    &mut lines,
                    min + Vec3::splat(0.015),
                    max - Vec3::splat(0.015),
                    col,
                );
            }
        }
    }

    lines
}
