#version 450

layout(location = 0) in vec3 in_pos;
layout(location = 1) in vec2 in_uv;
layout(location = 2) in uint in_layer;
layout(location = 3) in uint in_packed_face;
layout(location = 4) in float in_ao;

layout(push_constant) uniform PushConstants {
    mat4 view_proj;
    vec4 cam_pos_fog_start;
    vec4 sun_dir_fog_end;
    vec4 params;
} pc;

layout(location = 0) out vec2 out_uv;
layout(location = 1) out float out_layer;
layout(location = 2) out float out_face;
layout(location = 3) out float out_emissive;
layout(location = 4) out float out_ao;
layout(location = 5) out vec3 out_world_pos;

void main() {
    out_world_pos = in_pos;
    out_uv = in_uv;
    out_layer = float(in_layer);
    float em = step(7.5, float(in_packed_face));
    out_emissive = em;
    out_face = float(in_packed_face) - em * 8.0;
    out_ao = in_ao;
    gl_Position = pc.view_proj * vec4(in_pos, 1.0);
}
