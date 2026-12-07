#version 450

layout(set = 0, binding = 0) uniform sampler2DArray u_textures;

layout(push_constant) uniform PushConstants {
    mat4 view_proj;
    vec4 cam_pos_fog_start;
    vec4 sun_dir_fog_end;
    vec4 params; // x = alpha_cutoff, y = directional sun, z = shadow quality, w = sun layer
} pc;

layout(location = 0) in vec2 in_uv;
layout(location = 1) in float in_layer;
layout(location = 2) in float in_face;
layout(location = 3) in float in_emissive;
layout(location = 4) in float in_ao;
layout(location = 5) in vec3 in_world_pos;

layout(location = 0) out vec4 out_color;

const vec3 NORMALS[6] = vec3[6](
    vec3( 0.0,  1.0,  0.0),
    vec3( 0.0, -1.0,  0.0),
    vec3( 1.0,  0.0,  0.0),
    vec3(-1.0,  0.0,  0.0),
    vec3( 0.0,  0.0,  1.0),
    vec3( 0.0,  0.0, -1.0)
);

void main() {
    // Greedy-merged faces carry uv past 1.0 (one tile per block), so wrap
    // into the tile first; the inset then only keeps samples off the border.
    vec2 uv = clamp(fract(in_uv), 0.001, 0.999);
    vec4 albedo = texture(u_textures, vec3(uv, floor(in_layer + 0.5)));
    if (albedo.a < pc.params.x) {
        discard;
    }

    // params.w = sun-disc layer: the sky billboard is fullbright and never
    // fogged, no matter how far past the fog band it is anchored.
    if (abs(in_layer - pc.params.w) < 0.5) {
        out_color = vec4(albedo.rgb, albedo.a);
        return;
    }

    int fi = clamp(int(floor(in_face + 0.5)), 0, 5);
    vec3 n = NORMALS[fi];
    vec3 sun_dir = normalize(pc.sun_dir_fog_end.xyz);

    // Wrap lighting: the terminator fades smoothly as a face turns away from
    // the sun instead of flipping between lit and unlit at the ninety-degree
    // edge, so adjacent faces grade into each other.
    float ndl = smoothstep(-0.35, 0.65, dot(n, sun_dir));
    float hemi = n.y * 0.5 + 0.5;
    vec3 ambient = mix(vec3(0.42, 0.46, 0.54), vec3(0.66, 0.78, 0.94), hemi);
    // params.y = directional sun term (always on; vertical shadows come
    // from the baked light map, not from this term).
    vec3 sun_light = vec3(1.06, 0.99, 0.88) * ndl * 0.62 * pc.params.y;
    float face_boost = (fi == 0) ? 1.04 : (fi == 1) ? 0.70 : (fi == 2 || fi == 3) ? 0.92 : 0.84;
    // Vertex light (sky level x contact AO) gates the whole shaded term.
    // The square root keeps corners gentle (0.80 -> 0.89) but still drives
    // a sealed room's zero all the way to true black.
    float ao_shade = sqrt(clamp(in_ao, 0.0, 1.0));

    vec3 lit = albedo.rgb * (ambient * 0.78 + sun_light) * face_boost * ao_shade;
    if (in_emissive > 0.5) {
        lit = mix(lit, albedo.rgb * vec3(1.18, 1.06, 0.88), 0.82);
    }

    vec3 view_vec = in_world_pos - pc.cam_pos_fog_start.xyz;
    float dist = length(view_vec);
    float fog_t = smoothstep(pc.cam_pos_fog_start.w, pc.sun_dir_fog_end.w, dist);
    vec3 vdir = view_vec / max(dist, 0.0001);
    float sun_glow = pow(max(dot(vdir, sun_dir), 0.0), 3.0);
    vec3 fog_col = mix(vec3(0.79, 0.90, 0.99), vec3(0.95, 0.93, 0.86), sun_glow * 0.35);
    lit = mix(lit, fog_col, fog_t);

    // Subtle filmic highlight roll-off
    lit = (lit / (vec3(1.0) + lit * 0.14)) * 1.11;
    out_color = vec4(lit, albedo.a);
}
