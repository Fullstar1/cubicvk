//! Procedural 16x16 pixel-art `VK_IMAGE_VIEW_TYPE_2D_ARRAY` texture generator & Vulkan uploader.
//! Zero external PNG assets required and zero texture-atlas edge bleeding.

use anyhow::{bail, Result};
use ash::vk;

use crate::player_model::{paint_skin_layers, PLAYER_LAYER_COUNT};
use crate::prototype::{BlockPrototype, BlockRegistry};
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

/// Decode one embedded base-block PNG (must be exactly 16x16) into RGBA8.
fn decode_base_png(bytes: &[u8], name: &str) -> Vec<u8> {
    let mut decoder = png::Decoder::new(std::io::Cursor::new(bytes));
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = decoder
        .read_info()
        .unwrap_or_else(|err| panic!("assets/blocks/{name}.png: {err}"));
    assert_eq!(
        (reader.info().width, reader.info().height),
        (16, 16),
        "assets/blocks/{name}.png must be 16x16"
    );
    let mut buf = vec![0u8; reader.output_buffer_size()];
    let info = reader
        .next_frame(&mut buf)
        .unwrap_or_else(|err| panic!("assets/blocks/{name}.png: {err}"));
    match info.color_type {
        png::ColorType::Rgba => buf,
        png::ColorType::Rgb => {
            let mut rgba = Vec::with_capacity(1024);
            for pixel in buf[..16 * 16 * 3].chunks_exact(3) {
                rgba.extend_from_slice(&[pixel[0], pixel[1], pixel[2], 255]);
            }
            rgba
        }
        png::ColorType::Grayscale => {
            let mut rgba = Vec::with_capacity(1024);
            for &luma in buf[..16 * 16].iter() {
                rgba.extend_from_slice(&[luma, luma, luma, 255]);
            }
            rgba
        }
        png::ColorType::GrayscaleAlpha => {
            let mut rgba = Vec::with_capacity(1024);
            for pixel in buf[..16 * 16 * 2].chunks_exact(2) {
                rgba.extend_from_slice(&[pixel[0], pixel[0], pixel[0], pixel[1]]);
            }
            rgba
        }
        other => panic!("assets/blocks/{name}.png: unsupported colour type {other:?}"),
    }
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

    // The eleven base block textures ship as plain 16x16 PNGs in assets/blocks
    // and decode straight into their array slots (array position = layer number,
    // the slots the prototypes name). The art lives in files; the engine never
    // paints base block pixels itself.
    const BASE_PNGS: [(&str, &[u8]); 11] = [
        (
            "grass_top",
            include_bytes!("../../assets/blocks/grass_top.png"),
        ),
        (
            "grass_side",
            include_bytes!("../../assets/blocks/grass_side.png"),
        ),
        ("dirt", include_bytes!("../../assets/blocks/dirt.png")),
        ("stone", include_bytes!("../../assets/blocks/stone.png")),
        ("cobble", include_bytes!("../../assets/blocks/cobble.png")),
        (
            "log_side",
            include_bytes!("../../assets/blocks/log_side.png"),
        ),
        ("log_top", include_bytes!("../../assets/blocks/log_top.png")),
        ("planks", include_bytes!("../../assets/blocks/planks.png")),
        ("brick", include_bytes!("../../assets/blocks/brick.png")),
        ("glass", include_bytes!("../../assets/blocks/glass.png")),
        ("lamp", include_bytes!("../../assets/blocks/lamp.png")),
    ];
    for (layer, (name, bytes)) in BASE_PNGS.into_iter().enumerate() {
        let pixels = decode_base_png(bytes, name);
        let at = layer * 1024;
        buf[at..at + 1024].copy_from_slice(&pixels);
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
        // A mod-supplied PNG replaces the flat colour for this block. Connected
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

/// A mod's colour becomes a real, indexed 16x16 Vulkan texture layer: the
/// flat colour for opaque blocks, a translucent pane (with edge frames for the
/// connected variants) for transparent ones. Mod art that wants pixels ships a
/// `texture` PNG, which overrides this layer wholesale. Connected transparent
/// blocks reserve another 16 layers for the edge masks.
fn paint_mod_texture(buf: &mut [u8], proto: &BlockPrototype, layer: u32, mask: u8) {
    for y in 0..TEX_SIZE {
        for x in 0..TEX_SIZE {
            let mut alpha = if proto.transparent { 65.0 } else { 255.0 };
            let mut factor = 1.0;

            if proto.transparent {
                let frame = ((mask & 1 != 0) && x < 2)
                    || ((mask & 2 != 0) && x >= 14)
                    || ((mask & 4 != 0) && y >= 14)
                    || ((mask & 8 != 0) && y < 2);
                if frame {
                    factor = 0.88;
                    alpha = 255.0;
                }
            }

            let [r, g, b] = proto.color;
            let brighten = if factor < 1.0 { 22.0 } else { 0.0 };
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
