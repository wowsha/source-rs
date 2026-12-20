// Dynamic model pass (props, pickups, interactables, projectiles and other
// movable meshes).
//
// Original WGSL written for this project. Geometry is a static mesh vertex /
// index buffer (LOD0 studio meshes transformed per instance by a model
// matrix supplied as instanced vertex attributes). Shared camera/fog/sun
// uniforms come from the scene uniform bind group (group 0); group 1 binds
// the mesh material's sRGB base texture, a sampler and a material colour.
//
// Group 2 binds the per-instance map lighting storage buffer (`InstanceLight`):
// the leaf ambient light cube sampled at the instance origin, the top-4 P6
// dynamic world lights cached there, and `(has_lighting, sun_scale,
// half_lambert, emissive)`. When `has_lighting > 0.5` the fragment evaluates
// the same ambient-cube directional blend, direct sun diffuse and world-light
// attenuation as the static-prop path in `textured.wgsl`; entries without
// lighting keep the legacy ambient-constant + sun fallback. Alpha-tested
// texels are discarded and output alpha preserves texture * tint opacity.
//
// Opaque, depth-tested and depth-writing so models sort correctly against the
// static world and each other.

struct Uniforms {
    view_proj: mat4x4<f32>,
    lightmap_scale: f32,
    lighting_mode: u32,
    fog_start: f32,
    fog_end: f32,
    fog_color: vec3<f32>,
    fog_max_density: f32,
    camera_eye: vec3<f32>,
    zfar: f32,
    exposure: f32,
    znear: f32,
    water_time: f32,
    sun_enabled: f32,
    sun_direction: vec3<f32>,
    sun_cos_outer: f32,
    sun_color: vec3<f32>,
    sun_cos_inner: f32,
    cam_forward: vec3<f32>,
    cam_tan_half_fovy: f32,
    cam_right: vec3<f32>,
    cam_aspect: f32,
    sky_enabled: f32,
    _sky_pad1: f32,
    _sky_pad2: f32,
    _sky_pad3: f32,
    // Player HEV flashlight spot light (all-zero w = disabled).
    flashlight_pos_intensity: vec4<f32>,
    flashlight_dir_range: vec4<f32>,
    flashlight_color_spot: vec4<f32>,
    flashlight_params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> uniforms: Uniforms;

struct MaterialParams {
    // rgb = mesh/base colour (linear), a = opacity multiplier.
    color: vec4<f32>,
};

@group(1) @binding(0) var base_texture: texture_2d<f32>;
@group(1) @binding(1) var base_sampler: sampler;
@group(1) @binding(2) var<uniform> material: MaterialParams;

struct WorldLight {
    // xyz = world position, w = type (0 none, 1 point, 2 spot, 3 directional).
    position_kind: vec4<f32>,
    // rgb = linear intensity, w = spot exponent.
    color_exponent: vec4<f32>,
    // xyz = (constant, linear, quadratic) distance attenuation, w = stopdot.
    attenuation_stopdot: vec4<f32>,
    // xyz = direction, w = stopdot2.
    direction_stopdot2: vec4<f32>,
};

struct InstanceLight {
    // Face order +x, -x, +y, -y, +z, -z (RGB in .xyz).
    ambient: array<vec4<f32>, 6>,
    lights: array<WorldLight, 4>,
    // x = has_lighting, y = sun_scale (ambient/occlusion folded), z =
    // half_lambert, w = emissive additive factor.
    params: vec4<f32>,
};

@group(2) @binding(0) var<storage, read> instance_lights: array<InstanceLight>;

fn apply_light_attenuation(coeff: vec3<f32>, dist: f32) -> f32 {
    return coeff.x + coeff.y * dist + coeff.z * dist * dist;
}

fn world_light_attenuation(light: WorldLight, world_pos: vec3<f32>) -> f32 {
    let kind = i32(light.position_kind.w + 0.5);
    if (kind != 1 && kind != 2) {
        return 1.0;
    }
    let to_light = light.position_kind.xyz - world_pos;
    let dist = length(to_light);
    let denom = max(apply_light_attenuation(light.attenuation_stopdot.xyz, dist), 1.0e-6);
    var attenuation = 1.0 / denom;
    if (kind == 2) {
        let light_dir = to_light / max(dist, 1.0e-6);
        let angle_dot = dot(light.direction_stopdot2.xyz, -light_dir);
        let stopdot = light.attenuation_stopdot.w;
        let stopdot2 = light.direction_stopdot2.w;
        let range = max(stopdot - stopdot2, 1.0e-4);
        let angle_att = clamp((angle_dot - stopdot2) / range, 0.0, 1.0);
        attenuation *= clamp(pow(max(angle_att, 0.01), light.color_exponent.w), 0.0, 1.0);
    }
    return attenuation;
}

fn world_light_direction(light: WorldLight, world_pos: vec3<f32>) -> vec3<f32> {
    if (i32(light.position_kind.w + 0.5) == 3) {
        return -light.direction_stopdot2.xyz;
    }
    let delta = light.position_kind.xyz - world_pos;
    let len = length(delta);
    if (len <= 1.0e-6) {
        return vec3<f32>(0.0, 0.0, 1.0);
    }
    return delta / len;
}

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    // Instance model matrix columns (world = M * local).
    @location(3) m0: vec4<f32>,
    @location(4) m1: vec4<f32>,
    @location(5) m2: vec4<f32>,
    @location(6) m3: vec4<f32>,
    // Per-instance tint (rgb, a = alpha multiplier).
    @location(7) tint: vec4<f32>,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) world_pos: vec3<f32>,
    @location(2) world_normal: vec3<f32>,
    @location(3) color: vec3<f32>,
    @location(4) alpha: f32,
    @location(5) @interpolate(flat) light_index: f32,
};

@vertex
fn vs_main(
    input: VertexInput,
    @builtin(instance_index) instance_index: u32,
) -> VertexOutput {
    var output: VertexOutput;
    let model = mat4x4<f32>(input.m0, input.m1, input.m2, input.m3);
    let world = model * vec4<f32>(input.position, 1.0);
    output.clip_position = uniforms.view_proj * world;
    output.world_pos = world.xyz;
    let normal_mat = mat3x3<f32>(
        model[0].xyz,
        model[1].xyz,
        model[2].xyz,
    );
    let raw_normal = normal_mat * input.normal;
    let len = length(raw_normal);
    if (len > 0.0001) {
        output.world_normal = raw_normal / len;
    } else {
        output.world_normal = vec3<f32>(0.0, 0.0, 1.0);
    }
    output.uv = input.uv;
    output.color = input.tint.rgb * material.color.rgb;
    output.alpha = input.tint.a * material.color.a;
    output.light_index = f32(instance_index);
    return output;
}

// Screen-space fade overlay (intro fades): fullscreen triangle drawn after
// every world pass, alpha-blended over the frame.
struct FadeParams {
    color: vec4<f32>,
};

@group(0) @binding(0) var<uniform> fade: FadeParams;

@vertex
fn vs_fade(@builtin(vertex_index) vertex_index: u32) -> @builtin(position) vec4<f32> {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    return vec4<f32>(positions[vertex_index], 0.0, 1.0);
}

@fragment
fn fs_fade() -> @location(0) vec4<f32> {
    return fade.color;
}

@fragment
fn fs_main(input: VertexOutput) -> @location(0) vec4<f32> {
    let texel = textureSample(base_texture, base_sampler, input.uv);
    let out_alpha = texel.a * input.alpha;
    if (texel.a < 0.05 || out_alpha <= 0.001) {
        discard;
    }
    let albedo = max(texel.rgb * input.color, vec3<f32>(0.0));
    var lit = albedo * 0.55;
    if (uniforms.sun_enabled > 0.5) {
        let ndl = max(dot(normalize(input.world_normal), normalize(uniforms.sun_direction)), 0.0);
        lit = lit + albedo * uniforms.sun_color * (ndl * 0.75);
    } else {
        lit = albedo * 0.85;
    }
    let light_count = arrayLength(&instance_lights);
    if (light_count > 0u) {
        let slot = min(u32(max(input.light_index, 0.0) + 0.5), light_count - 1u);
        let light = instance_lights[slot];
        if (light.params.x > 0.5) {
            let n = normalize(input.world_normal);
            let sq = n * n;
            let sum_sq = sq.x + sq.y + sq.z;
            var weights = vec3<f32>(1.0 / 3.0);
            if (sum_sq > 1.0e-8) {
                weights = sq / sum_sq;
            }
            let face_x = select(0u, 1u, n.x < 0.0);
            let face_y = select(2u, 3u, n.y < 0.0);
            let face_z = select(4u, 5u, n.z < 0.0);
            // Ambient cube directional blend (matches AmbientCube::directional).
            let ambient = light.ambient[face_x].rgb * weights.x
                + light.ambient[face_y].rgb * weights.y
                + light.ambient[face_z].rgb * weights.z;
            let half_lambert = light.params.z > 0.5;
            var map_lit = albedo * max(ambient, vec3<f32>(0.0));
            if (uniforms.sun_enabled > 0.5 && light.params.y > 0.0) {
                let sun_dir = normalize(uniforms.sun_direction);
                let ndl = dot(n, sun_dir);
                var visibility = max(ndl, 0.0);
                if (half_lambert) {
                    let wrapped = ndl * 0.5 + 0.5;
                    visibility = wrapped * wrapped;
                }
                map_lit += albedo * max(uniforms.sun_color, vec3<f32>(0.0))
                    * visibility * light.params.y;
            }
            var dynamic_diffuse = vec3<f32>(0.0);
            for (var i = 0u; i < 4u; i = i + 1u) {
                let wl = light.lights[i];
                if (wl.position_kind.w < 0.5) {
                    continue;
                }
                let attenuation = world_light_attenuation(wl, input.world_pos);
                if (attenuation <= 0.0) {
                    continue;
                }
                let light_dir = world_light_direction(wl, input.world_pos);
                let ndl = dot(n, light_dir);
                var visibility = max(ndl, 0.0);
                if (half_lambert) {
                    let wrapped = ndl * 0.5 + 0.5;
                    visibility = wrapped * wrapped;
                }
                dynamic_diffuse += wl.color_exponent.rgb * attenuation * visibility;
            }
            map_lit += albedo * max(dynamic_diffuse, vec3<f32>(0.0));
            map_lit += albedo * max(light.params.w, 0.0);
            lit = map_lit;
        }
    }
    let fog_color = max(uniforms.fog_color, vec3<f32>(0.0));
    let fogged = apply_fog_scene(
        lit,
        input.world_pos,
        uniforms.camera_eye,
        uniforms.fog_start,
        uniforms.fog_end,
        uniforms.fog_max_density,
        fog_color,
        0.0,
    );
    return vec4<f32>(fogged * uniforms.exposure, out_alpha);
}
