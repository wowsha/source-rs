//! Per-chunk water shader parameters (`water.wgsl` group 1 binding 13).
//!
//! One [`WaterFxUniform`] per scene chunk (plus a disabled entry at index
//! 0, matching `Vertex::fx_index`), uploaded in a storage buffer that is
//! rebuilt with the scene cache. Packing is ten `vec4<f32>` (160 bytes),
//! mirrored by the WGSL `WaterFx` struct:
//!
//! - `scroll_normal`: `scroll1.xy`, `scroll2.xy`
//! - `normal_scale_bump`: `$scale.xy`, normal-map strength, bump strength
//! - `refract`: `$refractamount`, linear `$refracttint.rgb`
//! - `reflect`: `$reflectamount`, linear `$reflecttint.rgb`
//! - `fog_color`: linear water fog RGB, `$fogenable` (0/1)
//! - `fog_range`: `$fogstart`, `$fogend`, reserved, reserved
//! - `cheap`: cheap-water start, cheap-water end, `$forcecheap`,
//!   `$waterblurrefract`
//! - `flags`: normal map present, normal map 2 present, flow/DUDV map
//!   present, cubemap envmap present (all 0/1 after GPU upload validity)
//! - `flow`: `$flow_bumpstrength`, `$flow_timeintervalinseconds`,
//!   `$flow_uvscrolldistance`, `$abovewater`
//! - `envmap_tint`: `$envmaptint.rgb`, `$forceenvmap` (0/1)
//!
//! Chunks without parsed [`WaterParams`] get the procedural P18 defaults
//! (procedural two-octave ripple, 800/1600 cheap-water LOD, scene-fog
//! height fog), preserving the existing P18 GPU probes while shipped
//! `Water` materials supply real VMT parameters.

use engine_core::scene::{MeshChunk, WaterParams};

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct WaterFxUniform {
    pub scroll_normal: [f32; 4],
    pub normal_scale_bump: [f32; 4],
    pub refract: [f32; 4],
    pub reflect: [f32; 4],
    pub fog_color: [f32; 4],
    pub fog_range: [f32; 4],
    pub cheap: [f32; 4],
    pub flags: [f32; 4],
    pub flow: [f32; 4],
    pub envmap_tint: [f32; 4],
}

fn finite(value: f32, fallback: f32) -> f32 {
    if value.is_finite() { value } else { fallback }
}

fn color3(value: [f32; 3], fallback: [f32; 3]) -> [f32; 3] {
    [
        finite(value[0], fallback[0]),
        finite(value[1], fallback[1]),
        finite(value[2], fallback[2]),
    ]
}

impl WaterFxUniform {
    /// Procedural P18 defaults (chunk without `WaterParams` / unused slot).
    pub(crate) fn disabled() -> Self {
        Self {
            // scroll1, scroll2: gentle crossing drift.
            scroll_normal: [0.015, 0.011, -0.012, 0.017],
            // scale xy, normal-map strength, bump strength.
            normal_scale_bump: [1.0, 1.0, 0.85, 1.0],
            // refract amount 2.0 -> 2.0 * 0.03 = 0.06 UV distortion (P18).
            refract: [2.0, 1.0, 1.0, 1.0],
            reflect: [1.0, 1.0, 1.0, 1.0],
            // fog_enabled = 0 -> height fog uses scene fog uniforms.
            fog_color: [0.0, 0.0, 0.0, 0.0],
            fog_range: [0.0, 200.0, 0.0, 0.0],
            // P18 LOD 800..1600, no force-cheap, no blur.
            cheap: [800.0, 1600.0, 0.0, 0.0],
            // No normal/flow/envmap textures in the procedural fallback.
            flags: [0.0; 4],
            flow: [1.0, 0.4, 0.2, 1.0],
            envmap_tint: [1.0, 1.0, 1.0, 0.0],
        }
    }

    /// Package one chunk's parsed water parameters. `normal_valid`,
    /// `normal2_valid`, `flow_valid` and `envmap_valid` reflect whether
    /// the referenced GPU textures/cubemap uploaded successfully.
    pub(crate) fn from_chunk(
        chunk: &MeshChunk,
        normal_valid: bool,
        normal2_valid: bool,
        flow_valid: bool,
        envmap_valid: bool,
    ) -> Self {
        let Some(params) = chunk.water else {
            let mut fx = Self::disabled();
            if envmap_valid {
                fx.flags[3] = 1.0;
                if let Some(env) = chunk.envmap {
                    fx.envmap_tint = [
                        finite(env.tint[0], 1.0),
                        finite(env.tint[1], 1.0),
                        finite(env.tint[2], 1.0),
                        0.0,
                    ];
                }
            }
            return fx;
        };
        let scale = [
            finite(params.normal_scale[0], 1.0),
            finite(params.normal_scale[1], 1.0),
        ];
        let scroll1 = [
            finite(params.scroll1[0], 0.0),
            finite(params.scroll1[1], 0.0),
        ];
        let scroll2 = [
            finite(params.scroll2[0], 0.0),
            finite(params.scroll2[1], 0.0),
        ];
        let refract_tint = color3(params.refract_tint, [1.0, 1.0, 1.0]);
        let reflect_tint = color3(params.reflect_tint, [1.0, 1.0, 1.0]);
        let fog_color = color3(params.fog_color, [0.0, 0.0, 0.0]);
        let envmap_tint = chunk
            .envmap
            .map(|env| color3(env.tint, [1.0, 1.0, 1.0]))
            .unwrap_or([1.0, 1.0, 1.0]);
        let force_envmap = if params.force_envmap { 1.0 } else { 0.0 };
        Self {
            scroll_normal: [scroll1[0], scroll1[1], scroll2[0], scroll2[1]],
            normal_scale_bump: [
                scale[0],
                scale[1],
                0.85,
                finite(params.flow_bump_strength, 1.0).max(0.0),
            ],
            refract: [
                finite(params.refract_amount, 0.0).clamp(-4.0, 4.0),
                refract_tint[0],
                refract_tint[1],
                refract_tint[2],
            ],
            reflect: [
                finite(params.reflect_amount, 0.8).clamp(-4.0, 4.0),
                reflect_tint[0],
                reflect_tint[1],
                reflect_tint[2],
            ],
            fog_color: [
                fog_color[0],
                fog_color[1],
                fog_color[2],
                if params.fog_enabled { 1.0 } else { 0.0 },
            ],
            fog_range: [
                finite(params.fog_start, 0.0),
                finite(params.fog_end, 200.0),
                1.0, // parsed Water VMT marker (HL2 fresnel / reflectance)
                0.0,
            ],
            cheap: [
                finite(params.cheap_start, 500.0).max(0.0),
                finite(params.cheap_end, 1000.0).max(0.0),
                if params.force_cheap { 1.0 } else { 0.0 },
                if params.blur_refract { 1.0 } else { 0.0 },
            ],
            flags: [
                if normal_valid { 1.0 } else { 0.0 },
                if normal2_valid { 1.0 } else { 0.0 },
                if flow_valid { 1.0 } else { 0.0 },
                if envmap_valid { 1.0 } else { 0.0 },
            ],
            flow: [
                finite(params.flow_bump_strength, 1.0).max(0.0),
                finite(params.flow_time_interval, 0.4).max(0.01),
                finite(params.flow_scroll_distance, 0.2),
                if params.above_water { 1.0 } else { 0.0 },
            ],
            envmap_tint: [envmap_tint[0], envmap_tint[1], envmap_tint[2], force_envmap],
        }
    }
}

/// FNV-1a digest of the raw [`WaterParams`] values, used by the scene
/// signature so VMT parameter changes invalidate the cached GPU water
/// buffer/bind groups even when geometry lengths stay unchanged.
pub(crate) fn water_params_digest(params: Option<&WaterParams>) -> u64 {
    fn mix(hash: &mut u64, bytes: &[u8]) {
        for &byte in bytes {
            *hash ^= u64::from(byte);
            *hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    fn mix_u32(hash: &mut u64, value: u32) {
        mix(hash, &value.to_le_bytes());
    }
    fn mix_f32(hash: &mut u64, value: f32) {
        mix(hash, &value.to_bits().to_le_bytes());
    }
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    match params {
        None => mix_u32(&mut hash, 0),
        Some(p) => {
            mix_u32(&mut hash, 1);
            mix_u32(&mut hash, p.normal_map.unwrap_or(u32::MAX));
            mix_u32(&mut hash, p.normal_map2.unwrap_or(u32::MAX));
            mix_u32(&mut hash, p.flow_map.unwrap_or(u32::MAX));
            mix_f32(&mut hash, p.refract_amount);
            for c in p.refract_tint {
                mix_f32(&mut hash, c);
            }
            mix_f32(&mut hash, p.reflect_amount);
            for c in p.reflect_tint {
                mix_f32(&mut hash, c);
            }
            mix_u32(&mut hash, u32::from(p.fog_enabled));
            for c in p.fog_color {
                mix_f32(&mut hash, c);
            }
            mix_f32(&mut hash, p.fog_start);
            mix_f32(&mut hash, p.fog_end);
            for c in p.scroll1.into_iter().chain(p.scroll2).chain(p.normal_scale) {
                mix_f32(&mut hash, c);
            }
            mix_f32(&mut hash, p.cheap_start);
            mix_f32(&mut hash, p.cheap_end);
            mix_u32(&mut hash, u32::from(p.force_cheap));
            mix_u32(&mut hash, u32::from(p.force_envmap));
            mix_u32(&mut hash, u32::from(p.blur_refract));
            mix_u32(&mut hash, u32::from(p.above_water));
            mix_f32(&mut hash, p.flow_bump_strength);
            mix_f32(&mut hash, p.flow_time_interval);
            mix_f32(&mut hash, p.flow_scroll_distance);
        }
    }
    hash
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_core::scene::EnvmapParams;

    #[test]
    fn uniform_layout_is_ten_vec4() {
        assert_eq!(std::mem::size_of::<WaterFxUniform>(), 160);
        let fx = WaterFxUniform::disabled();
        assert_eq!(fx.refract[0], 2.0);
        assert_eq!(fx.reflect[0], 1.0);
        assert_eq!(fx.cheap[0], 800.0);
        assert_eq!(fx.cheap[1], 1600.0);
        assert_eq!(fx.flags, [0.0; 4]);
    }

    #[test]
    fn from_chunk_packs_vmt_params_and_validity_flags() {
        let params = WaterParams {
            normal_map: Some(1),
            normal_map2: Some(2),
            flow_map: Some(3),
            refract_amount: 0.5,
            refract_tint: [0.9, 0.8, 0.7],
            reflect_amount: 0.25,
            reflect_tint: [0.6, 0.7, 0.8],
            fog_enabled: true,
            fog_color: [0.01, 0.02, 0.03],
            fog_start: 100.0,
            fog_end: 500.0,
            scroll1: [0.01, 0.02],
            scroll2: [-0.03, 0.04],
            normal_scale: [2.0, 3.0],
            cheap_start: 2000.0,
            cheap_end: 3000.0,
            force_cheap: true,
            force_envmap: false,
            blur_refract: true,
            above_water: false,
            flow_bump_strength: 1.5,
            flow_time_interval: 0.25,
            flow_scroll_distance: 0.4,
        };
        let chunk = MeshChunk {
            water: Some(params),
            envmap: Some(EnvmapParams {
                tint: [0.5, 0.6, 0.7],
                ..Default::default()
            }),
            ..Default::default()
        };
        let fx = WaterFxUniform::from_chunk(&chunk, true, false, true, true);
        assert_eq!(fx.scroll_normal, [0.01, 0.02, -0.03, 0.04]);
        assert_eq!(fx.normal_scale_bump[0], 2.0);
        assert_eq!(fx.normal_scale_bump[1], 3.0);
        assert_eq!(fx.normal_scale_bump[3], 1.5);
        assert_eq!(fx.refract, [0.5, 0.9, 0.8, 0.7]);
        assert_eq!(fx.reflect, [0.25, 0.6, 0.7, 0.8]);
        assert_eq!(fx.fog_color, [0.01, 0.02, 0.03, 1.0]);
        assert_eq!(fx.fog_range[0], 100.0);
        assert_eq!(fx.fog_range[1], 500.0);
        assert_eq!(fx.fog_range[2], 1.0);
        assert_eq!(fx.cheap, [2000.0, 3000.0, 1.0, 1.0]);
        assert_eq!(fx.flags, [1.0, 0.0, 1.0, 1.0]);
        assert_eq!(fx.flow, [1.5, 0.25, 0.4, 0.0]);
        assert_eq!(fx.envmap_tint, [0.5, 0.6, 0.7, 0.0]);
        // `$forceenvmap` rides in envmap_tint.w and selects the cubemap
        // reflection branch over the sky cube.
        let mut forced_scene = chunk.clone();
        if let Some(water) = &mut forced_scene.water {
            water.force_envmap = true;
        }
        let forced = WaterFxUniform::from_chunk(&forced_scene, true, false, true, true);
        assert_eq!(forced.envmap_tint, [0.5, 0.6, 0.7, 1.0]);
        assert_ne!(
            water_params_digest(Some(&params)),
            water_params_digest(None)
        );
        let mut changed = params;
        changed.refract_amount = 0.75;
        assert_ne!(
            water_params_digest(Some(&params)),
            water_params_digest(Some(&changed))
        );
    }
}
