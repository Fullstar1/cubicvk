//! Procedural 16x16 pixel-art `VK_IMAGE_VIEW_TYPE_2D_ARRAY` texture generator & Vulkan uploader.
//! Zero external PNG assets required and zero texture-atlas edge bleeding.

use anyhow::{bail, Result};
use ash::vk;

use crate::player_model::{paint_skin_layers, PLAYER_LAYER_COUNT};
use crate::prototype::{BlockPrototype, BlockRegistry, Pattern};
use crate::vulkan::buffer::{host_coherent, GpuBuffer};
use crate::vulkan::context::VkContext;
use crate::world::block::{GLASS_VARIANT_BASE, GLASS_VARIANT_COUNT};

const TEX_SIZE: u32 = 16;

pub struct TextureArray {
    pub image: vk::Image,
    pub memory: vk::DeviceMemory,
    pub view: vk::ImageView,
    pub sampler: vk::Sampler,
    /// Array layer of `ui/panel.png`, when that optional file exists.
    pub ui_panel: Option<u32>,
    /// Array layer of `ui/button.png`, when that optional file exists.
    pub ui_button: Option<u32>,
}

/// Optional interface textures: `ui/panel.png` and `ui/button.png` next to the
/// game replace the flat fills of menu panels and buttons. Any PNG size works;
/// it is sampled as one 16x16 array layer to match the pixel-art look.
#[derive(Default)]
pub struct UiTextures {
    pub panel: Option<[u8; 1024]>,
    pub button: Option<[u8; 1024]>,
}

impl UiTextures {
    /// Loads both files from the `ui/` directory; missing files stay `None`.
    pub fn load() -> Self {
        Self {
            panel: load_ui_png("ui/panel.png"),
            button: load_ui_png("ui/button.png"),
        }
    }

    fn layer_count(&self) -> u32 {
        u32::from(self.panel.is_some()) + u32::from(self.button.is_some())
    }
}

/// Decodes a UI PNG (any size, RGB/RGBA/gray) and nearest-scales it to 16x16.
fn load_ui_png(path: &str) -> Option<[u8; 1024]> {
    let file = std::fs::File::open(path).ok()?;
    let mut decoder = png::Decoder::new(std::io::BufReader::new(file));
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = decoder.read_info().ok()?;
    let mut buf = vec![0u8; reader.output_buffer_size()];
    let info = reader.next_frame(&mut buf).ok()?;
    let width = info.width as usize;
    let height = info.height as usize;
    if width == 0 || height == 0 {
        return None;
    }
    let mut rgba: Vec<u8> = Vec::with_capacity(width * height * 4);
    match info.color_type {
        png::ColorType::Rgba => rgba.extend_from_slice(&buf[..width * height * 4]),
        png::ColorType::Rgb => {
            for pixel in buf[..width * height * 3].chunks_exact(3) {
                rgba.extend_from_slice(&[pixel[0], pixel[1], pixel[2], 255]);
            }
        }
        png::ColorType::Grayscale => {
            for &luma in buf[..width * height].iter() {
                rgba.extend_from_slice(&[luma, luma, luma, 255]);
            }
        }
        png::ColorType::GrayscaleAlpha => {
            for pixel in buf[..width * height * 2].chunks_exact(2) {
                rgba.extend_from_slice(&[pixel[0], pixel[0], pixel[0], pixel[1]]);
            }
        }
        other => {
            log::warn!("{path}: unsupported PNG color type {other:?}");
            return None;
        }
    }
    Some(resize_nearest_16(&rgba, width as u32, height as u32))
}

/// Nearest-neighbour scale of an RGBA buffer to exactly 16x16.
fn resize_nearest_16(rgba: &[u8], width: u32, height: u32) -> [u8; 1024] {
    let mut out = [0u8; 1024];
    for y in 0..16u32 {
        for x in 0..16u32 {
            let sx = x * width / 16;
            let sy = y * height / 16;
            let src = ((sy * width + sx) * 4) as usize;
            let dst = ((y * 16 + x) * 4) as usize;
            if src + 4 <= rgba.len() {
                out[dst..dst + 4].copy_from_slice(&rgba[src..src + 4]);
            }
        }
    }
    out
}

/// Array layer of the procedural sun disc: right after the player skins.
pub fn sun_layer(registry: &BlockRegistry) -> u32 {
    registry.texture_layer_count() + PLAYER_LAYER_COUNT
}

impl TextureArray {
    pub fn create_procedural(
        ctx: &VkContext,
        registry: &BlockRegistry,
        ui: &UiTextures,
    ) -> Result<Self> {
        // Block layers first, then the procedural player skins for LAN
        // multiplayer, then the sky sun disc, then the optional interface
        // textures.
        let layers = registry.texture_layer_count() + PLAYER_LAYER_COUNT + 1 + ui.layer_count();
        let max_layers = unsafe {
            ctx.instance
                .get_physical_device_properties(ctx.physical_device)
                .limits
                .max_image_array_layers
        };
        if layers > max_layers {
            bail!("{layers} block texture layers requested, GPU supports {max_layers}");
        }
        let pixels = generate_pixels(registry, ui);
        let base = registry.texture_layer_count() + PLAYER_LAYER_COUNT + 1;
        let ui_panel = ui.panel.map(|_| base);
        let ui_button = ui.button.map(|_| base + u32::from(ui.panel.is_some()));
        let staging = GpuBuffer::new(
            ctx,
            pixels.len() as vk::DeviceSize,
            vk::BufferUsageFlags::TRANSFER_SRC,
            &[host_coherent()],
        )?;
        staging.write_host(ctx, &pixels)?;

        let img_info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk::Format::R8G8B8A8_UNORM)
            .extent(vk::Extent3D {
                width: TEX_SIZE,
                height: TEX_SIZE,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(layers)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);

        let image = unsafe { ctx.device.create_image(&img_info, None)? };
        let req = unsafe { ctx.device.get_image_memory_requirements(image) };
        let mem_type =
            ctx.find_memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)?;
        let alloc = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(mem_type);
        let memory = unsafe { ctx.device.allocate_memory(&alloc, None)? };
        unsafe { ctx.device.bind_image_memory(image, memory, 0)? };

        ctx.immediate_submit(|cmd| {
            let sub = vk::ImageSubresourceRange::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR)
                .level_count(1)
                .layer_count(layers);

            let to_dst = [vk::ImageMemoryBarrier::default()
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .src_access_mask(vk::AccessFlags::empty())
                .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .image(image)
                .subresource_range(sub)];
            unsafe {
                ctx.device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &to_dst,
                );
            }

            let copy = [vk::BufferImageCopy::default()
                .image_subresource(
                    vk::ImageSubresourceLayers::default()
                        .aspect_mask(vk::ImageAspectFlags::COLOR)
                        .layer_count(layers),
                )
                .image_extent(vk::Extent3D {
                    width: TEX_SIZE,
                    height: TEX_SIZE,
                    depth: 1,
                })];
            unsafe {
                ctx.device.cmd_copy_buffer_to_image(
                    cmd,
                    staging.buffer,
                    image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &copy,
                );
            }

            let to_shader = [vk::ImageMemoryBarrier::default()
                .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ)
                .image(image)
                .subresource_range(sub)];
            unsafe {
                ctx.device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::FRAGMENT_SHADER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &to_shader,
                );
            }
        })?;

        staging.destroy(ctx);

        let view_info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D_ARRAY)
            .format(vk::Format::R8G8B8A8_UNORM)
            .subresource_range(
                vk::ImageSubresourceRange::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .level_count(1)
                    .layer_count(layers),
            );
        let view = unsafe { ctx.device.create_image_view(&view_info, None)? };

        let sampler_info = vk::SamplerCreateInfo::default()
            .mag_filter(vk::Filter::NEAREST)
            .min_filter(vk::Filter::NEAREST)
            .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
            .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE);
        let sampler = unsafe { ctx.device.create_sampler(&sampler_info, None)? };

        Ok(Self {
            image,
            memory,
            view,
            sampler,
            ui_panel,
            ui_button,
        })
    }

    pub fn destroy(self, ctx: &VkContext) {
        unsafe {
            ctx.device.destroy_sampler(self.sampler, None);
            ctx.device.destroy_image_view(self.view, None);
            ctx.device.destroy_image(self.image, None);
            ctx.device.free_memory(self.memory, None);
        }
    }
}

fn hash2(x: u32, y: u32, seed: u32) -> f32 {
    let mut n = x
        .wrapping_mul(374_761_393)
        .wrapping_add(y.wrapping_mul(668_265_263))
        .wrapping_add(seed.wrapping_mul(1_442_695_041));
    n ^= n >> 13;
    n = n.wrapping_mul(1_274_126_177);
    (n ^ (n >> 16)) as f32 / u32::MAX as f32
}

#[allow(clippy::too_many_arguments)]
fn put(buf: &mut [u8], layer: u32, x: u32, y: u32, r: f32, g: f32, b: f32, a: f32) {
    let i = ((layer * 256 + y * 16 + x) * 4) as usize;
    buf[i] = r.clamp(0.0, 255.0) as u8;
    buf[i + 1] = g.clamp(0.0, 255.0) as u8;
    buf[i + 2] = b.clamp(0.0, 255.0) as u8;
    buf[i + 3] = a.clamp(0.0, 255.0) as u8;
}

fn generate_pixels(registry: &BlockRegistry, ui: &UiTextures) -> Vec<u8> {
    let total_layers = registry.texture_layer_count() + PLAYER_LAYER_COUNT + 1 + ui.layer_count();
    let mut buf = vec![0u8; (TEX_SIZE * TEX_SIZE * total_layers * 4) as usize];

    // Layer 2: Dirt
    for y in 0..16 {
        for x in 0..16 {
            let n = hash2(x, y, 11);
            let n2 = hash2(x >> 1, y >> 1, 29);
            let (mut r, mut g, mut b) = (
                134.0 + (n - 0.5) * 26.0 + (n2 - 0.5) * 14.0,
                93.0 + (n - 0.5) * 20.0 + (n2 - 0.5) * 10.0,
                61.0 + (n - 0.5) * 15.0 + (n2 - 0.5) * 8.0,
            );
            if n > 0.91 {
                r = 122.0;
                g = 116.0;
                b = 109.0;
            }
            put(&mut buf, 2, x, y, r, g, b, 255.0);
        }
    }

    // Layer 0: Grass Top
    for y in 0..16 {
        for x in 0..16 {
            let n = hash2(x, y, 3);
            let c = hash2(x >> 1, y >> 1, 7);
            put(
                &mut buf,
                0,
                x,
                y,
                88.0 + (n - 0.5) * 18.0 + (c - 0.5) * 14.0,
                166.0 + (n - 0.5) * 24.0 + (c - 0.5) * 18.0,
                62.0 + (n - 0.5) * 12.0,
                255.0,
            );
        }
    }

    // Layer 1: Grass Side
    const FRINGE: [u32; 16] = [3, 4, 4, 3, 2, 3, 5, 4, 3, 3, 4, 5, 3, 2, 3, 4];
    for y in 0..16 {
        for x in 0..16 {
            let cut = FRINGE[x as usize];
            if y < cut {
                let n = hash2(x, y, 37);
                let s = if y + 1 == cut { 0.86 } else { 1.0 };
                put(
                    &mut buf,
                    1,
                    x,
                    y,
                    (86.0 + (n - 0.5) * 16.0) * s,
                    (162.0 + (n - 0.5) * 22.0) * s,
                    (59.0 + (n - 0.5) * 10.0) * s,
                    255.0,
                );
            } else {
                // Read the dirt pixel BEFORE calling `put`: `put` takes `&mut buf`, so the
                // reads cannot happen inside its argument list (error E0502).
                let di = ((2 * 256 + y * 16 + x) * 4) as usize;
                let sh = if y == cut { 0.74 } else { 1.0 };
                let dr = f32::from(buf[di]) * sh;
                let dg = f32::from(buf[di + 1]) * sh;
                let db = f32::from(buf[di + 2]) * sh;
                put(&mut buf, 1, x, y, dr, dg, db, 255.0);
            }
        }
    }

    // Layer 3: Stone
    for y in 0..16 {
        let band = (y as f32 * 0.95).sin() * 4.5;
        for x in 0..16 {
            let n = hash2(x, y, 53);
            let st = hash2(x >> 2, y, 61);
            let v = 131.0 + band + (n - 0.5) * 16.0 + (st - 0.5) * 16.0;
            put(&mut buf, 3, x, y, v - 2.0, v + 1.0, v + 7.0, 255.0);
        }
    }

    // Layer 4: Cobblestone
    for y in 0..16 {
        for x in 0..16 {
            let row = y >> 2;
            let shift = (row & 1) * 3;
            let sx = (x + shift) & 15;
            let n = hash2(x, y, 71);
            let seam = (y & 3) == 3 || (sx % 5 == 4);
            let v = if seam {
                72.0 + (n - 0.5) * 12.0
            } else {
                let cell = hash2(sx / 5, row, 79);
                114.0 + cell * 34.0 + (n - 0.5) * 14.0
            };
            put(&mut buf, 4, x, y, v - 1.0, v + 1.0, v + 5.0, 255.0);
        }
    }

    // Layer 5 & 6: Oak Log Side & Top
    for y in 0..16 {
        for x in 0..16 {
            let col = hash2(x, 0, 83);
            let grain = hash2(x, y >> 1, 89);
            let ridge = match x % 4 {
                0 => -16.0,
                2 => 10.0,
                _ => 0.0,
            } + (col - 0.5) * 18.0;
            let g = ridge + (grain - 0.5) * 16.0;
            put(
                &mut buf,
                5,
                x,
                y,
                104.0 + g,
                77.0 + g * 0.78,
                49.0 + g * 0.55,
                255.0,
            );

            let dx = x as f32 - 7.5;
            let dy = y as f32 - 7.5;
            let n = hash2(x, y, 97);
            if dx.abs().max(dy.abs()) > 6.4 {
                let v = (n - 0.5) * 16.0;
                put(
                    &mut buf,
                    6,
                    x,
                    y,
                    96.0 + v,
                    70.0 + v * 0.75,
                    45.0 + v * 0.55,
                    255.0,
                );
            } else {
                let ring = if (dx.hypot(dy) * 2.55).sin() > 0.15 {
                    10.0
                } else {
                    -11.0
                };
                let v = ring + (n - 0.5) * 10.0;
                put(
                    &mut buf,
                    6,
                    x,
                    y,
                    178.0 + v,
                    141.0 + v * 0.82,
                    92.0 + v * 0.62,
                    255.0,
                );
            }
        }
    }

    // Layer 7: Oak Planks
    for y in 0..16 {
        let board = y >> 2;
        let ly = y & 3;
        let joint = (board * 7 + 4) % 16;
        let tint = if board % 2 == 0 { 5.0 } else { -5.0 };
        for x in 0..16 {
            let n = hash2(x, y, 107);
            if ly == 3 || x == joint {
                put(&mut buf, 7, x, y, 126.0, 92.0, 54.0, 255.0);
            } else {
                let v = (if ly == 0 { 11.0 } else { 0.0 }) + tint + (n - 0.5) * 10.0;
                put(
                    &mut buf,
                    7,
                    x,
                    y,
                    189.0 + v,
                    145.0 + v * 0.8,
                    89.0 + v * 0.56,
                    255.0,
                );
            }
        }
    }

    // Layer 8: Terracotta Brick
    for y in 0..16 {
        let row = y >> 2;
        let ly = y & 3;
        let shift = (row & 1) * 4;
        for x in 0..16 {
            let sx = (x + shift) & 15;
            let n = hash2(x, y, 131);
            if ly == 3 || (sx & 7) == 7 {
                let m = 204.0 + (n - 0.5) * 12.0;
                put(&mut buf, 8, x, y, m, m - 7.0, m - 16.0, 255.0);
            } else {
                let bid = hash2(sx >> 3, row, 137);
                let t = (bid - 0.5) * 24.0 + (n - 0.5) * 12.0 + if ly == 0 { 12.0 } else { 0.0 };
                put(
                    &mut buf,
                    8,
                    x,
                    y,
                    166.0 + t,
                    77.0 + t * 0.48,
                    56.0 + t * 0.36,
                    255.0,
                );
            }
        }
    }

    // Layer 9: Framed Glass
    for y in 0..16 {
        for x in 0..16 {
            let border = x == 0 || x == 15 || y == 0 || y == 15;
            let rim = x == 1 || x == 14 || y == 1 || y == 14;
            let glint = matches!(
                (x, y),
                (3, 4) | (4, 3) | (3, 5) | (5, 3) | (11, 12) | (12, 11)
            );
            if border {
                put(&mut buf, 9, x, y, 152.0, 206.0, 224.0, 255.0);
            } else if rim {
                put(&mut buf, 9, x, y, 204.0, 238.0, 250.0, 210.0);
            } else if glint {
                put(&mut buf, 9, x, y, 240.0, 252.0, 255.0, 225.0);
            } else {
                put(&mut buf, 9, x, y, 165.0, 222.0, 242.0, 48.0);
            }
        }
    }

    // Layer 10: Amber Lamp
    for y in 0..16 {
        for x in 0..16 {
            let edge = x == 0 || x == 15 || y == 0 || y == 15;
            if edge {
                put(&mut buf, 10, x, y, 78.0, 56.0, 42.0, 255.0);
            } else {
                let d = (x as f32 - 7.5).hypot(y as f32 - 7.5) / 8.5;
                let glow = (1.0 - d * 0.58).max(0.0);
                put(
                    &mut buf,
                    10,
                    x,
                    y,
                    230.0 + glow * 25.0,
                    140.0 + glow * 95.0,
                    42.0 + glow * 105.0,
                    255.0,
                );
            }
        }
    }

    // Layers 19..34: Connectable glass edge-frame variants (bit0=left, bit1=right,
    // bit2=bottom, bit3=top). mask=0 renders as a pure translucent pane (fully connected).
    for mask in 0..GLASS_VARIANT_COUNT {
        let layer = GLASS_VARIANT_BASE + mask;
        let left_f = (mask & 0x1) != 0;
        let right_f = (mask & 0x2) != 0;
        let bottom_f = (mask & 0x4) != 0;
        let top_f = (mask & 0x8) != 0;
        for y in 0..16 {
            for x in 0..16 {
                let frame_edge = (left_f && x < 2)
                    || (right_f && x >= 14)
                    || (bottom_f && y >= 14)
                    || (top_f && y < 2);
                if frame_edge {
                    let bevel = (left_f && x == 2)
                        || (right_f && x == 13)
                        || (bottom_f && y == 13)
                        || (top_f && y == 2);
                    if bevel {
                        put(&mut buf, layer, x, y, 204.0, 238.0, 250.0, 230.0);
                    } else {
                        put(&mut buf, layer, x, y, 152.0, 206.0, 224.0, 255.0);
                    }
                } else {
                    let glint = mask != 0
                        && matches!(
                            (x, y),
                            (3, 4) | (4, 3) | (3, 5) | (5, 3) | (11, 12) | (12, 11)
                        );
                    if glint {
                        put(&mut buf, layer, x, y, 240.0, 252.0, 255.0, 225.0);
                    } else {
                        put(&mut buf, layer, x, y, 165.0, 222.0, 242.0, 48.0);
                    }
                }
            }
        }
    }

    for proto in registry.mod_prototypes() {
        paint_mod_texture(&mut buf, proto, proto.layers[0], 0b1111);
        if let Some(start) = proto.connected_start {
            for mask in 0..16 {
                paint_mod_texture(&mut buf, proto, start + mask, mask as u8);
            }
        }
        // A mod-supplied PNG replaces the procedural pattern for this block. Connected
        // glass is rejected at load, so layer[0] is the single layer all faces sample.
        if let Some(pixels) = &proto.texture_rgba {
            let base = proto.layers[0] as usize * 256 * 4;
            buf[base..base + 1024].copy_from_slice(&pixels[..]);
        }
    }

    paint_skin_layers(&mut buf, registry.texture_layer_count());

    // The sky sun: a warm disc the renderer draws as a fog-free billboard
    // through the voxel pipeline (its layer index travels in push-constant w).
    let sun_layer = registry.texture_layer_count() + PLAYER_LAYER_COUNT;
    for y in 0..TEX_SIZE {
        for x in 0..TEX_SIZE {
            let dx = x as f32 - 7.5;
            let dy = y as f32 - 7.5;
            let radius = (dx * dx + dy * dy).sqrt() / 7.5;
            if radius > 1.0 {
                continue;
            }
            put(
                &mut buf,
                sun_layer,
                x,
                y,
                255.0,
                252.0 - radius * 60.0,
                170.0 - radius * 95.0,
                255.0,
            );
        }
    }

    // Optional interface textures: panel first, then button.
    let base = registry.texture_layer_count() + PLAYER_LAYER_COUNT + 1;
    if let Some(px) = &ui.panel {
        let at = base as usize * 1024;
        buf[at..at + 1024].copy_from_slice(px);
    }
    if let Some(px) = &ui.button {
        let at = (base + u32::from(ui.panel.is_some())) as usize * 1024;
        buf[at..at + 1024].copy_from_slice(px);
    }

    buf
}

/// A mod's color/pattern becomes a real, indexed 16x16 Vulkan texture layer.
/// Connected transparent blocks reserve another 16 layers for the edge masks.
fn paint_mod_texture(buf: &mut [u8], proto: &BlockPrototype, layer: u32, mask: u8) {
    for y in 0..TEX_SIZE {
        for x in 0..TEX_SIZE {
            let noise = hash2(x, y, u32::from(proto.id.0) + 311);
            let mut factor = 0.85 + noise * 0.3;
            let mut alpha = if proto.transparent { 65.0 } else { 255.0 };
            let mut frame = false;

            if proto.transparent || proto.pattern == Pattern::Glass {
                frame = ((mask & 1 != 0) && x < 2)
                    || ((mask & 2 != 0) && x >= 14)
                    || ((mask & 4 != 0) && y >= 14)
                    || ((mask & 8 != 0) && y < 2);
                if frame {
                    factor = 0.88;
                    alpha = 255.0;
                }
            } else if proto.pattern == Pattern::Bricks {
                let row = y / 4;
                if y % 4 == 3 || (x + row % 2 * 4) % 8 == 7 {
                    factor = 0.52;
                } else if y % 4 == 0 {
                    factor += 0.1;
                }
            } else if proto.pattern == Pattern::Planks {
                if y % 4 == 3 || x == (y / 4 * 7 + 4) % 16 {
                    factor = 0.62;
                } else if y % 4 == 0 {
                    factor += 0.1;
                }
            }

            let [r, g, b] = proto.color;
            let brighten = if frame { 22.0 } else { 0.0 };
            put(
                buf,
                layer,
                x,
                y,
                f32::from(r) * factor + brighten,
                f32::from(g) * factor + brighten,
                f32::from(b) * factor + brighten,
                alpha,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::world::block::BUILTIN_TEX_LAYER_COUNT;

    #[test]
    fn texture_size_matches_registry_layers() {
        let registry = BlockRegistry::builtin();
        let pixels = generate_pixels(&registry, &UiTextures::default());
        assert_eq!(
            pixels.len(),
            (16 * 16 * (BUILTIN_TEX_LAYER_COUNT + PLAYER_LAYER_COUNT + 1) * 4) as usize
        );
        assert_eq!(pixels[(9 * 256 * 4) + 3], 255); // framed glass edge
    }

    #[test]
    fn included_mod_gets_real_texture_layers_and_connected_glass_variants() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("mods");
        let registry = BlockRegistry::load_from_dir(&root).unwrap();
        let pixels = generate_pixels(&registry, &UiTextures::default());
        assert_eq!(
            pixels.len(),
            (16 * 16 * (registry.texture_layer_count() + PLAYER_LAYER_COUNT + 1) * 4) as usize
        );

        let bricks = registry.id("copperworks:copper_bricks").unwrap();
        let glass = registry.id("copperworks:smoked_glass").unwrap();
        assert_eq!(registry.get(bricks).layers[0], 35);
        assert_eq!(registry.get(glass).layers[0], 36);
        let start = registry.get(glass).connected_start.unwrap();
        assert_eq!(registry.texture_layer_count(), start + 16);

        let alpha = |layer: u32, x: u32, y: u32| -> u8 {
            pixels[((layer * 256 + y * 16 + x) * 4 + 3) as usize]
        };
        assert_eq!(alpha(start, 0, 0), 65); // connected: no frame anywhere
        assert_eq!(alpha(start + 15, 0, 0), 255); // outer corner: framed
        assert_eq!(alpha(start + 15, 8, 8), 65); // transparent center
        assert_eq!(alpha(registry.get(bricks).layers[0], 8, 8), 255);
    }
}
