#version 450

layout(location = 0) in vec2 in_pos;
layout(location = 1) in vec2 in_uv;
layout(location = 2) in vec4 in_color;
layout(location = 3) in uvec2 in_glyph;
// Block texture-array layer for hotbar icons, or a negative value for flat colour/glyphs.
layout(location = 4) in float in_layer;

layout(push_constant) uniform HudPush {
    vec2 resolution;
} pc;

layout(location = 0) out vec2 out_uv;
layout(location = 1) out vec4 out_color;
layout(location = 2) flat out uvec2 out_glyph;
layout(location = 3) flat out float out_layer;

void main() {
    // HUD positions are physical pixels, with (0, 0) at the top left. Vulkan clip space
    // has Y pointing down, exactly like framebuffer/pixel coordinates, so (0, 0) maps to
    // NDC (-1, -1) and `resolution` maps to (1, 1) without any flip.
    vec2 ndc = in_pos / pc.resolution * 2.0 - 1.0;
    gl_Position = vec4(ndc, 0.0, 1.0);
    out_uv = in_uv;
    out_color = in_color;
    out_glyph = in_glyph;
    out_layer = in_layer;
}
