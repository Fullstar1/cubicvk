//! Vulkan graphics pipelines: opaque voxels, alpha-blended glass, and 3D wireframe overlays.
//! Embedded SPIR-V bytecode is compiled automatically by `build.rs`.

use std::mem::{offset_of, size_of};

use anyhow::Result;
use ash::vk;
use bytemuck::{Pod, Zeroable};

use crate::ui::HudVertex;
use crate::vulkan::context::VkContext;
use crate::world::mesher::VoxelVertex;

const VOXEL_VERT_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/voxel.vert.spv"));
const VOXEL_FRAG_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/voxel.frag.spv"));
const LINE_VERT_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/line.vert.spv"));
const LINE_FRAG_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/line.frag.spv"));
const HUD_VERT_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/hud.vert.spv"));
const HUD_FRAG_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/hud.frag.spv"));

/// SPIR-V for `name` (`"voxel.frag"` and friends): a `shaders/<name>.spv`
/// file next to the game overrides the embedded build-time module, so players
/// can compile their own GLSL (`glslangValidator -V`) and drop it in without
/// rebuilding. Files without the SPIR-V magic are ignored with a warning.
fn spirv_bytes(name: &str, embedded: &[u8]) -> Vec<u8> {
    let path = std::path::Path::new("shaders").join(format!("{name}.spv"));
    match std::fs::read(&path) {
        Ok(bytes) => {
            let valid =
                bytes.len() >= 4 && bytes.len() % 4 == 0 && bytes[0..4] == [0x03, 0x02, 0x23, 0x07];
            if valid {
                log::info!("Using custom shader {}", path.display());
                bytes
            } else {
                log::warn!(
                    "Ignoring invalid SPIR-V {}; using the built-in module",
                    path.display()
                );
                embedded.to_vec()
            }
        }
        Err(_) => embedded.to_vec(),
    }
}

/// 112-byte push constant block (<= 128-byte guaranteed Vulkan minimum).
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct VoxelPushConstants {
    pub view_proj: [[f32; 4]; 4],
    pub cam_pos_fog_start: [f32; 4],
    pub sun_dir_fog_end: [f32; 4],
    /// x = alpha cutoff, y = shadows (sun term), z = soft shadows (ambient
    /// occlusion); toggled live from the graphics settings.
    pub params: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct LineVertex {
    pub pos: [f32; 3],
    pub color: [f32; 4],
}

pub struct Pipelines {
    pub voxel_layout: vk::PipelineLayout,
    pub voxel_opaque: vk::Pipeline,
    pub voxel_trans: vk::Pipeline,
    pub line_layout: vk::PipelineLayout,
    pub line: vk::Pipeline,
    pub hud_layout: vk::PipelineLayout,
    pub hud: vk::Pipeline,
}

impl Pipelines {
    pub fn create(
        ctx: &VkContext,
        render_pass: vk::RenderPass,
        tex_set_layout: vk::DescriptorSetLayout,
    ) -> Result<Self> {
        let v_vert = create_shader_module(ctx, &spirv_bytes("voxel.vert", VOXEL_VERT_SPV))?;
        let v_frag = create_shader_module(ctx, &spirv_bytes("voxel.frag", VOXEL_FRAG_SPV))?;
        let l_vert = create_shader_module(ctx, &spirv_bytes("line.vert", LINE_VERT_SPV))?;
        let l_frag = create_shader_module(ctx, &spirv_bytes("line.frag", LINE_FRAG_SPV))?;
        let h_vert = create_shader_module(ctx, &spirv_bytes("hud.vert", HUD_VERT_SPV))?;
        let h_frag = create_shader_module(ctx, &spirv_bytes("hud.frag", HUD_FRAG_SPV))?;

        let set_layouts = [tex_set_layout];
        let v_push = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT)
            .offset(0)
            .size(size_of::<VoxelPushConstants>() as u32)];
        let voxel_layout = unsafe {
            ctx.device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&set_layouts)
                    .push_constant_ranges(&v_push),
                None,
            )?
        };

        let voxel_opaque =
            build_voxel_pipeline(ctx, render_pass, voxel_layout, v_vert, v_frag, false)?;
        let voxel_trans =
            build_voxel_pipeline(ctx, render_pass, voxel_layout, v_vert, v_frag, true)?;

        let l_push = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::VERTEX)
            .offset(0)
            .size(size_of::<[[f32; 4]; 4]>() as u32)];
        let line_layout = unsafe {
            ctx.device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&l_push),
                None,
            )?
        };
        let line = build_line_pipeline(ctx, render_pass, line_layout, l_vert, l_frag)?;

        let h_push = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::VERTEX)
            .offset(0)
            .size(size_of::<[f32; 2]>() as u32)];
        // The HUD shares the world's texture descriptor set: hotbar icons sample the
        // block texture array, everything else is flat colour or packed glyphs.
        let hud_layout = unsafe {
            ctx.device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&set_layouts)
                    .push_constant_ranges(&h_push),
                None,
            )?
        };
        let hud = build_hud_pipeline(ctx, render_pass, hud_layout, h_vert, h_frag)?;

        unsafe {
            ctx.device.destroy_shader_module(v_vert, None);
            ctx.device.destroy_shader_module(v_frag, None);
            ctx.device.destroy_shader_module(l_vert, None);
            ctx.device.destroy_shader_module(l_frag, None);
            ctx.device.destroy_shader_module(h_vert, None);
            ctx.device.destroy_shader_module(h_frag, None);
        }

        Ok(Self {
            voxel_layout,
            voxel_opaque,
            voxel_trans,
            line_layout,
            line,
            hud_layout,
            hud,
        })
    }

    pub fn destroy(self, ctx: &VkContext) {
        unsafe {
            ctx.device.destroy_pipeline(self.voxel_opaque, None);
            ctx.device.destroy_pipeline(self.voxel_trans, None);
            ctx.device.destroy_pipeline_layout(self.voxel_layout, None);
            ctx.device.destroy_pipeline(self.line, None);
            ctx.device.destroy_pipeline_layout(self.line_layout, None);
            ctx.device.destroy_pipeline(self.hud, None);
            ctx.device.destroy_pipeline_layout(self.hud_layout, None);
        }
    }
}

fn create_shader_module(ctx: &VkContext, bytes: &[u8]) -> Result<vk::ShaderModule> {
    let words: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    let info = vk::ShaderModuleCreateInfo::default().code(&words);
    Ok(unsafe { ctx.device.create_shader_module(&info, None)? })
}

fn build_voxel_pipeline(
    ctx: &VkContext,
    render_pass: vk::RenderPass,
    layout: vk::PipelineLayout,
    vert: vk::ShaderModule,
    frag: vk::ShaderModule,
    transparent: bool,
) -> Result<vk::Pipeline> {
    let stages = [
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(vert)
            .name(c"main"),
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(frag)
            .name(c"main"),
    ];

    let bindings = [vk::VertexInputBindingDescription::default()
        .binding(0)
        .stride(size_of::<VoxelVertex>() as u32)
        .input_rate(vk::VertexInputRate::VERTEX)];

    let attribs = [
        vk::VertexInputAttributeDescription::default()
            .location(0)
            .binding(0)
            .format(vk::Format::R32G32B32_SFLOAT)
            .offset(offset_of!(VoxelVertex, pos) as u32),
        vk::VertexInputAttributeDescription::default()
            .location(1)
            .binding(0)
            .format(vk::Format::R32G32_SFLOAT)
            .offset(offset_of!(VoxelVertex, uv) as u32),
        vk::VertexInputAttributeDescription::default()
            .location(2)
            .binding(0)
            .format(vk::Format::R32_SFLOAT)
            .offset(offset_of!(VoxelVertex, layer) as u32),
        vk::VertexInputAttributeDescription::default()
            .location(3)
            .binding(0)
            .format(vk::Format::R32_SFLOAT)
            .offset(offset_of!(VoxelVertex, packed_face) as u32),
        vk::VertexInputAttributeDescription::default()
            .location(4)
            .binding(0)
            .format(vk::Format::R32_SFLOAT)
            .offset(offset_of!(VoxelVertex, ao) as u32),
    ];

    let vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
        .vertex_binding_descriptions(&bindings)
        .vertex_attribute_descriptions(&attribs);
    let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
    let viewport_state = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(1)
        .scissor_count(1);
    // Transparent pass (glass) draws double-sided: the rim you see through a
    // pane is its far inner face, which back-face culling used to hide.
    let cull_mode = if transparent {
        vk::CullModeFlags::NONE
    } else {
        vk::CullModeFlags::BACK
    };
    let rasterizer = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::FILL)
        .line_width(1.0)
        .cull_mode(cull_mode)
        .front_face(vk::FrontFace::COUNTER_CLOCKWISE);
    let multisample = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(vk::SampleCountFlags::TYPE_1);
    let depth = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(true)
        // Glass is alpha-tested (cutout): frames write depth so a far pane can never
        // blend over a nearer one; the translucent centre discards below the cutoff.
        .depth_write_enable(true)
        .depth_compare_op(vk::CompareOp::LESS_OR_EQUAL);

    let blend_attach = [vk::PipelineColorBlendAttachmentState::default()
        .color_write_mask(vk::ColorComponentFlags::RGBA)
        .blend_enable(transparent)
        .src_color_blend_factor(vk::BlendFactor::SRC_ALPHA)
        .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
        .color_blend_op(vk::BlendOp::ADD)
        .src_alpha_blend_factor(vk::BlendFactor::ONE)
        .dst_alpha_blend_factor(vk::BlendFactor::ZERO)
        .alpha_blend_op(vk::BlendOp::ADD)];
    let color_blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_attach);

    let dyn_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    let dynamic_state = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);

    let info = vk::GraphicsPipelineCreateInfo::default()
        .stages(&stages)
        .vertex_input_state(&vertex_input)
        .input_assembly_state(&input_assembly)
        .viewport_state(&viewport_state)
        .rasterization_state(&rasterizer)
        .multisample_state(&multisample)
        .depth_stencil_state(&depth)
        .color_blend_state(&color_blend)
        .dynamic_state(&dynamic_state)
        .layout(layout)
        .render_pass(render_pass)
        .subpass(0);

    let pipelines = unsafe {
        ctx.device
            .create_graphics_pipelines(vk::PipelineCache::null(), &[info], None)
            .map_err(|(_, e)| e)?
    };
    Ok(pipelines[0])
}

fn build_line_pipeline(
    ctx: &VkContext,
    render_pass: vk::RenderPass,
    layout: vk::PipelineLayout,
    vert: vk::ShaderModule,
    frag: vk::ShaderModule,
) -> Result<vk::Pipeline> {
    let stages = [
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(vert)
            .name(c"main"),
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(frag)
            .name(c"main"),
    ];

    let bindings = [vk::VertexInputBindingDescription::default()
        .binding(0)
        .stride(size_of::<LineVertex>() as u32)
        .input_rate(vk::VertexInputRate::VERTEX)];

    let attribs = [
        vk::VertexInputAttributeDescription::default()
            .location(0)
            .binding(0)
            .format(vk::Format::R32G32B32_SFLOAT)
            .offset(offset_of!(LineVertex, pos) as u32),
        vk::VertexInputAttributeDescription::default()
            .location(1)
            .binding(0)
            .format(vk::Format::R32G32B32A32_SFLOAT)
            .offset(offset_of!(LineVertex, color) as u32),
    ];

    let vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
        .vertex_binding_descriptions(&bindings)
        .vertex_attribute_descriptions(&attribs);
    let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::LINE_LIST);
    let viewport_state = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(1)
        .scissor_count(1);
    let rasterizer = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::FILL)
        .line_width(1.0)
        .cull_mode(vk::CullModeFlags::NONE);
    let multisample = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(vk::SampleCountFlags::TYPE_1);
    let depth = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(true)
        .depth_write_enable(false)
        .depth_compare_op(vk::CompareOp::LESS_OR_EQUAL);

    let blend_attach = [vk::PipelineColorBlendAttachmentState::default()
        .color_write_mask(vk::ColorComponentFlags::RGBA)
        .blend_enable(true)
        .src_color_blend_factor(vk::BlendFactor::SRC_ALPHA)
        .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
        .color_blend_op(vk::BlendOp::ADD)
        .src_alpha_blend_factor(vk::BlendFactor::ONE)
        .dst_alpha_blend_factor(vk::BlendFactor::ZERO)
        .alpha_blend_op(vk::BlendOp::ADD)];
    let color_blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_attach);

    let dyn_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    let dynamic_state = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);

    let info = vk::GraphicsPipelineCreateInfo::default()
        .stages(&stages)
        .vertex_input_state(&vertex_input)
        .input_assembly_state(&input_assembly)
        .viewport_state(&viewport_state)
        .rasterization_state(&rasterizer)
        .multisample_state(&multisample)
        .depth_stencil_state(&depth)
        .color_blend_state(&color_blend)
        .dynamic_state(&dynamic_state)
        .layout(layout)
        .render_pass(render_pass)
        .subpass(0);

    let pipelines = unsafe {
        ctx.device
            .create_graphics_pipelines(vk::PipelineCache::null(), &[info], None)
            .map_err(|(_, e)| e)?
    };
    Ok(pipelines[0])
}

/// One depth-free, alpha-blended triangle pass for every HUD shape and bitmap glyph.
fn build_hud_pipeline(
    ctx: &VkContext,
    render_pass: vk::RenderPass,
    layout: vk::PipelineLayout,
    vert: vk::ShaderModule,
    frag: vk::ShaderModule,
) -> Result<vk::Pipeline> {
    let stages = [
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(vert)
            .name(c"main"),
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(frag)
            .name(c"main"),
    ];
    let bindings = [vk::VertexInputBindingDescription::default()
        .binding(0)
        .stride(size_of::<HudVertex>() as u32)
        .input_rate(vk::VertexInputRate::VERTEX)];
    let attributes = [
        vk::VertexInputAttributeDescription::default()
            .location(0)
            .binding(0)
            .format(vk::Format::R32G32_SFLOAT)
            .offset(offset_of!(HudVertex, pos) as u32),
        vk::VertexInputAttributeDescription::default()
            .location(1)
            .binding(0)
            .format(vk::Format::R32G32_SFLOAT)
            .offset(offset_of!(HudVertex, uv) as u32),
        vk::VertexInputAttributeDescription::default()
            .location(2)
            .binding(0)
            .format(vk::Format::R32G32B32A32_SFLOAT)
            .offset(offset_of!(HudVertex, color) as u32),
        vk::VertexInputAttributeDescription::default()
            .location(3)
            .binding(0)
            .format(vk::Format::R32G32_UINT)
            .offset(offset_of!(HudVertex, glyph) as u32),
        vk::VertexInputAttributeDescription::default()
            .location(4)
            .binding(0)
            .format(vk::Format::R32_SFLOAT)
            .offset(offset_of!(HudVertex, layer) as u32),
    ];
    let input = vk::PipelineVertexInputStateCreateInfo::default()
        .vertex_binding_descriptions(&bindings)
        .vertex_attribute_descriptions(&attributes);
    let assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
    let viewport = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(1)
        .scissor_count(1);
    let rasterizer = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::FILL)
        .cull_mode(vk::CullModeFlags::NONE)
        .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
        .line_width(1.0);
    let multisample = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(vk::SampleCountFlags::TYPE_1);
    let depth = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(false)
        .depth_write_enable(false);
    let blend_attachments = [vk::PipelineColorBlendAttachmentState::default()
        .color_write_mask(vk::ColorComponentFlags::RGBA)
        .blend_enable(true)
        .src_color_blend_factor(vk::BlendFactor::SRC_ALPHA)
        .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
        .color_blend_op(vk::BlendOp::ADD)
        .src_alpha_blend_factor(vk::BlendFactor::ONE)
        .dst_alpha_blend_factor(vk::BlendFactor::ZERO)
        .alpha_blend_op(vk::BlendOp::ADD)];
    let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_attachments);
    let dynamic_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);
    let info = vk::GraphicsPipelineCreateInfo::default()
        .stages(&stages)
        .vertex_input_state(&input)
        .input_assembly_state(&assembly)
        .viewport_state(&viewport)
        .rasterization_state(&rasterizer)
        .multisample_state(&multisample)
        .depth_stencil_state(&depth)
        .color_blend_state(&blend)
        .dynamic_state(&dynamic)
        .layout(layout)
        .render_pass(render_pass)
        .subpass(0);
    Ok(unsafe {
        ctx.device
            .create_graphics_pipelines(vk::PipelineCache::null(), &[info], None)
            .map_err(|(_, err)| err)?[0]
    })
}
