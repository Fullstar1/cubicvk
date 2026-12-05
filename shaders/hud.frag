#version 450

// Same 16x16 procedural block texture array the world pass samples (set 0, binding 0).
layout(set = 0, binding = 0) uniform sampler2DArray u_textures;

layout(location = 0) in vec2 in_uv;
layout(location = 1) in vec4 in_color;
layout(location = 2) flat in uvec2 in_glyph;
layout(location = 3) flat in float in_layer;
layout(location = 0) out vec4 out_color;

void main() {
    // Textured quad (hotbar block icons): `in_uv` spans one layer of the texture array and
    // `in_color` tints/shades the face. Fully transparent texels are cut out.
    if (in_layer >= 0.0) {
        vec4 texel = texture(u_textures, vec3(in_uv, floor(in_layer + 0.5)));
        if (texel.a <= 0.0) {
            discard;
        }
        out_color = in_color * texel;
        return;
    }

    // Each glyph is two packed u32s: 8 rows of 8 bits from the font8x8 bitmap.
    // Solid shapes simply use all bits set. No font atlas or texture upload.
    ivec2 texel = ivec2(floor(clamp(in_uv, vec2(0.0), vec2(0.9999)) * 8.0));
    uint word = texel.y < 4 ? in_glyph.x : in_glyph.y;
    uint bit = uint((texel.y % 4) * 8 + texel.x);
    if (((word >> bit) & 1u) == 0u) {
        discard;
    }
    out_color = in_color;
}
