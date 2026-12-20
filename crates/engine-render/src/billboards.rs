//! Detail-sprite vertical billboards (`SCREEN_ALIGNED_VERTICAL`).
//!
//! `engine-world` emits each `prpd` detail sprite as one static descriptor
//! quad grouped into tint-bucket chunks tagged `SurfaceKind::Sprite`:
//! four consecutive positions `BL, BR, TR, TL` in the plane of the emitted
//! yaw-free quad — width `2 * half_width` along world +X, height `height`
//! along world +Z, bottom edge centred on the lifted sprite anchor (the
//! planted base). The descriptor quad also provides the static bounds used
//! by culling and tint sampling.
//!
//! At GPU cache-build time [`sprite_billboards`] converts each descriptor
//! quad into per-vertex billboard data (see [`BillboardVertex`]): the GPU
//! vertex `position` becomes the planted base anchor (identical for all
//! four corners of a sprite) and the new per-vertex `sprite` attribute
//! (location 11) carries `(corner_x, corner_y, half_width, height)` with
//! corners `(-1,0), (1,0), (1,1), (-1,1)`. Per frame the vertex shader
//! (`billboard_vertical_offset` in `scene_common.wgsl`, used by both the
//! textured and flat vertex entry points) expands the quad around that
//! anchor:
//!
//! - horizontal axis = `cam_right` projected onto the world XY plane and
//!   normalized (the camera's yaw-right vector; falls back to +X when the
//!   camera looks straight up/down and the projection vanishes),
//! - vertical axis = world +Z (world up stays vertical; no camera pitch,
//!   matching Source `SCREEN_ALIGNED_VERTICAL` detail sprites),
//! - base edge (`corner_y = 0`) stays fixed at the anchor on the terrain.
//!
//! [`billboard_vertical_position`] is the CPU mirror of the shader math,
//! used by the unit tests and kept in sync with `scene_common.wgsl`.

use engine_core::scene::{MeshChunk, SurfaceKind};

/// Per-vertex billboard data after converting a `SurfaceKind::Sprite`
/// descriptor quad. Stored in the GPU vertex buffer as `position = anchor`
/// plus the location-11 `sprite` attribute = `corner_dims`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct BillboardVertex {
    /// Planted sprite base (bottom-centre anchor) in world space.
    pub(crate) anchor: [f32; 3],
    /// `(corner_x, corner_y, half_width, height)`:
    /// `corner_x` in `{-1, +1}`, `corner_y` in `{0, 1}`.
    pub(crate) corner_dims: [f32; 4],
}

/// Corner local coordinates in the descriptor quad's vertex order
/// `BL, BR, TR, TL` (matches `engine-world::geometry::emit_detail_sprites`).
pub(crate) const SPRITE_QUAD_CORNERS: [[f32; 2]; 4] =
    [[-1.0, 0.0], [1.0, 0.0], [1.0, 1.0], [-1.0, 1.0]];

/// Convert a `SurfaceKind::Sprite` chunk's static descriptor quads into
/// per-vertex billboard data (parallel to `chunk.positions`). Returns
/// `None` for non-sprite chunks, malformed vertex counts, non-finite
/// vertices, or degenerate zero-width/zero-height quads; callers then keep
/// the original static vertices (no billboard attribute).
pub(crate) fn sprite_billboards(chunk: &MeshChunk) -> Option<Vec<BillboardVertex>> {
    if chunk.surface != SurfaceKind::Sprite {
        return None;
    }
    let positions = &chunk.positions;
    if positions.is_empty() || positions.len() % 4 != 0 {
        return None;
    }
    let mut out = Vec::with_capacity(positions.len());
    for quad in positions.chunks_exact(4) {
        let [bl, br, tr, tl] = [
            glam::Vec3::from_array(quad[0]),
            glam::Vec3::from_array(quad[1]),
            glam::Vec3::from_array(quad[2]),
            glam::Vec3::from_array(quad[3]),
        ];
        if !(bl.is_finite() && br.is_finite() && tr.is_finite() && tl.is_finite()) {
            return None;
        }
        let anchor = (bl + br) * 0.5;
        let half_width = (br - bl).length() * 0.5;
        let height = ((tl - bl).length() + (tr - br).length()) * 0.5;
        if !anchor.is_finite()
            || !half_width.is_finite()
            || !height.is_finite()
            || half_width <= 1e-6
            || height <= 1e-6
        {
            return None;
        }
        let anchor = anchor.to_array();
        for [corner_x, corner_y] in SPRITE_QUAD_CORNERS {
            out.push(BillboardVertex {
                anchor,
                corner_dims: [corner_x, corner_y, half_width, height],
            });
        }
    }
    Some(out)
}

/// CPU mirror of `billboard_vertical_offset` in `scene_common.wgsl`:
/// world-space offset from a billboard anchor for `corner_dims =
/// (corner_x, corner_y, half_width, height)` given the camera right vector.
/// Uses the normalized horizontal (`XY`) projection of `cam_right` and
/// world +Z up; falls back to +X when the horizontal projection is
/// degenerate (camera looking straight up/down).
#[cfg(test)]
pub(crate) fn billboard_vertical_offset(corner_dims: [f32; 4], cam_right: [f32; 3]) -> [f32; 3] {
    let mut rx = cam_right[0];
    let mut ry = cam_right[1];
    let len_sq = rx * rx + ry * ry;
    if len_sq.is_finite() && len_sq > 1e-8 {
        let inv = 1.0 / len_sq.sqrt();
        rx *= inv;
        ry *= inv;
    } else {
        rx = 1.0;
        ry = 0.0;
    }
    let horizontal = corner_dims[0] * corner_dims[2];
    [
        rx * horizontal,
        ry * horizontal,
        corner_dims[1] * corner_dims[3],
    ]
}

/// World-space position of one billboard corner (CPU mirror of the vertex
/// shader): `anchor + billboard_vertical_offset(corner_dims, cam_right)`.
#[cfg(test)]
pub(crate) fn billboard_vertical_position(
    anchor: [f32; 3],
    corner_dims: [f32; 4],
    cam_right: [f32; 3],
) -> [f32; 3] {
    let offset = billboard_vertical_offset(corner_dims, cam_right);
    [
        anchor[0] + offset[0],
        anchor[1] + offset[1],
        anchor[2] + offset[2],
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_core::scene::{Camera, RenderScene, TextureData};
    use glam::Vec3;

    fn descriptor_chunk(anchor: [f32; 3], half_width: f32, height: f32) -> MeshChunk {
        MeshChunk {
            positions: vec![
                [anchor[0] - half_width, anchor[1], anchor[2]],
                [anchor[0] + half_width, anchor[1], anchor[2]],
                [anchor[0] + half_width, anchor[1], anchor[2] + height],
                [anchor[0] - half_width, anchor[1], anchor[2] + height],
            ],
            uv: vec![[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]],
            indices: vec![0, 1, 2, 0, 2, 3],
            color: [1.0, 1.0, 1.0],
            surface: SurfaceKind::Sprite,
            ..Default::default()
        }
    }

    fn camera_right_for_yaw(yaw_deg: f32) -> ([f32; 3], [f32; 3]) {
        let yaw = yaw_deg.to_radians();
        let forward = Vec3::new(yaw.cos(), yaw.sin(), 0.0);
        // Camera basis convention in lib.rs: right = forward x up (+Z).
        let right = forward.cross(Vec3::Z);
        (forward.to_array(), right.to_array())
    }

    #[test]
    fn sprite_descriptor_derives_anchor_corners_and_dims() {
        let chunk = descriptor_chunk([10.0, 20.0, 30.0], 8.0, 32.0);
        let billboards = sprite_billboards(&chunk).expect("sprite chunk converts");
        assert_eq!(billboards.len(), 4);
        for (i, expected_corner) in SPRITE_QUAD_CORNERS.iter().enumerate() {
            let b = billboards[i];
            assert_eq!(b.anchor, [10.0, 20.0, 30.0], "planted base anchor");
            assert_eq!(
                b.corner_dims,
                [expected_corner[0], expected_corner[1], 8.0, 32.0],
                "corner {i}"
            );
        }
        // Non-sprite, malformed counts and degenerate quads do not convert.
        let mut opaque = chunk.clone();
        opaque.surface = SurfaceKind::Opaque;
        assert!(sprite_billboards(&opaque).is_none());
        let mut short = chunk.clone();
        short.positions.pop();
        assert!(sprite_billboards(&short).is_none());
        let mut flat = chunk.clone();
        flat.positions[2][2] = flat.positions[0][2];
        flat.positions[3][2] = flat.positions[1][2];
        assert!(sprite_billboards(&flat).is_none());
    }

    #[test]
    fn billboard_base_stays_fixed_and_faces_camera_yaw_never_edge_on() {
        let anchor = [10.0, 20.0, 30.0];
        let chunk = descriptor_chunk(anchor, 8.0, 32.0);
        let billboards = sprite_billboards(&chunk).expect("sprite chunk converts");

        let mut widths = Vec::new();
        for yaw in [0.0f32, 37.0, 90.0, 180.0, 270.0] {
            let (forward, cam_right) = camera_right_for_yaw(yaw);
            let points: Vec<Vec3> = billboards
                .iter()
                .map(|b| {
                    Vec3::from_array(billboard_vertical_position(
                        b.anchor,
                        b.corner_dims,
                        cam_right,
                    ))
                })
                .collect();
            // Descriptor order BL, BR, TR, TL.
            let (bl, br, tr, tl) = (points[0], points[1], points[2], points[3]);

            // Base edge midpoint stays planted at the anchor; bottom z fixed.
            let base_mid = (bl + br) * 0.5;
            assert!(
                (base_mid - Vec3::from_array(anchor)).length() < 1e-5,
                "yaw {yaw}: base midpoint {base_mid:?} moved off anchor"
            );
            assert!((bl.z - anchor[2]).abs() < 1e-5);
            assert!((br.z - anchor[2]).abs() < 1e-5);

            // Height stays world-up vertical and full sprite height.
            assert!(((tl.z - bl.z) - 32.0).abs() < 1e-4);
            assert!(((tr.z - br.z) - 32.0).abs() < 1e-4);
            assert!((tl.z - tr.z).abs() < 1e-4);
            assert!(((tl - bl) - Vec3::new(0.0, 0.0, 32.0)).length() < 1e-3);

            // Width is horizontal, full 2*half_width, and perpendicular to
            // the horizontal camera forward (quad faces the camera).
            let width = br - bl;
            assert!(width.z.abs() < 1e-5, "yaw {yaw}: width not horizontal");
            assert!((width.length() - 16.0).abs() < 1e-4);
            let forward_h = Vec3::from_array(forward);
            let width_dir = width.normalize();
            assert!(
                width_dir.dot(forward_h).abs() < 1e-5,
                "yaw {yaw}: width axis not perpendicular to camera forward"
            );
            let normal = width_dir.cross(Vec3::Z).normalize();
            let facing = normal.dot(forward_h).abs();
            assert!(
                facing > 0.999,
                "yaw {yaw}: billboard quad edge-on (facing {facing})"
            );
            widths.push(width_dir);
        }
        // Different camera yaws rotate the quad (not a static world quad).
        assert!(
            widths[0].dot(widths[2]).abs() < 1e-4,
            "+X and +Y views must use perpendicular quad orientations"
        );
    }

    #[test]
    fn billboard_drops_pitched_right_vector_and_keeps_world_up_vertical() {
        // If a caller supplies a cam_right with a vertical component (rolled
        // camera), the billboard still uses only its horizontal projection
        // and stays upright along world +Z.
        let right = [0.0, 0.6, 0.8];
        let pos = billboard_vertical_position([0.0, 0.0, 5.0], [1.0, 1.0, 2.0, 4.0], right);
        assert!((pos[0] - 0.0).abs() < 1e-5);
        assert!((pos[1] - 2.0).abs() < 1e-5);
        assert!((pos[2] - 9.0).abs() < 1e-5);
        // Looking straight up/down (zero horizontal cam_right) falls back
        // to +X instead of producing a zero-width degenerate quad.
        let fallback =
            billboard_vertical_position([0.0, 0.0, 0.0], [1.0, 1.0, 2.0, 4.0], [0.0, 0.0, 1.0]);
        assert!((fallback[0] - 2.0).abs() < 1e-5);
        assert!(fallback[1].abs() < 1e-5);
        assert!((fallback[2] - 4.0).abs() < 1e-5);
    }

    fn gpu_scene(translucent: bool, textured: bool) -> RenderScene {
        let mut chunk = descriptor_chunk([10.0, 0.0, 0.0], 2.0, 4.0);
        chunk.material = Some("detail/detailsprites".to_string());
        chunk.alpha_test = Some(0.5);
        chunk.translucent = translucent;
        if textured {
            chunk.texture = Some(0);
            chunk.tint = Some([1.0, 1.0, 1.0]);
        } else {
            chunk.color = [0.0, 0.8, 0.0];
        }
        RenderScene {
            chunks: vec![chunk],
            textures: if textured {
                vec![TextureData {
                    name: "test-sprite-green".to_string(),
                    width: 1,
                    height: 1,
                    rgba8: vec![0, 255, 0, 255],
                    mips: Vec::new(),
                }]
            } else {
                Vec::new()
            },
            ..Default::default()
        }
    }

    fn camera(eye: [f32; 3], forward: [f32; 3]) -> Camera {
        Camera {
            eye: Vec3::from_array(eye),
            forward: Vec3::from_array(forward),
            up: Vec3::Z,
            fov_y_deg: 60.0,
            aspect: 1.0,
            znear: 0.1,
            zfar: 1000.0,
        }
    }

    fn green_pixel_count(image: &[u8]) -> usize {
        // Clear colour is dark blue-grey (r~90, g~97, b~112 after sRGB);
        // the sprite is saturated green in both pipelines.
        image
            .chunks_exact(4)
            .filter(|px| {
                px[1] > 160 && px[1] > px[0].saturating_add(40) && px[1] > px[2].saturating_add(40)
            })
            .count()
    }

    /// GPU: a `SurfaceKind::Sprite` descriptor quad (static quad width along
    /// +X) must billboard toward the camera from two perpendicular yaws:
    /// looking along +X (where the static quad would be edge-on) and along
    /// +Y must both show a filled green sprite; the second view must reuse
    /// the cached geometry (billboard expansion is per-frame in the vertex
    /// shader, not baked into the scene cache).
    #[test]
    fn sprite_detail_billboard_faces_camera_from_two_yaws_gpu() {
        let size = 64u32;
        let view_x = camera([0.0, 0.0, 2.0], [1.0, 0.0, 0.0]);
        let view_y = camera([10.0, -10.0, 2.0], [0.0, 1.0, 0.0]);

        for (label, translucent, textured) in [
            ("textured-opaque", false, true),
            ("textured-translucent", true, true),
            ("flat-fallback", false, false),
        ] {
            let scene = gpu_scene(translucent, textured);
            // Fresh renderer per variant so geometry_rebuilds counts the
            // first upload cleanly.
            let mut renderer = match crate::Renderer::new_headless() {
                Ok(r) => r,
                Err(crate::RenderError::NoAdapter) => {
                    println!("SKIP: no GPU adapter available");
                    return;
                }
                Err(e) => panic!("headless renderer creation failed: {e}"),
            };
            let image_x = renderer
                .render_rgba(&scene, &view_x, size, size)
                .expect("sprite billboard +X render");
            let count_x = green_pixel_count(&image_x);
            let rebuilds_after_first = renderer.geometry_rebuilds();
            let image_y = renderer
                .render_rgba(&scene, &view_y, size, size)
                .expect("sprite billboard +Y render");
            let count_y = green_pixel_count(&image_y);
            let rebuilds_after_second = renderer.geometry_rebuilds();
            println!(
                "{label}: +X green pixels {count_x}, +Y green pixels {count_y}, \
                 geometry rebuilds {rebuilds_after_first}->{rebuilds_after_second}"
            );
            assert!(
                count_x > 120,
                "{label}: billboard must be visible looking +X (static \
                 descriptor quad would be edge-on); got {count_x} green pixels"
            );
            assert!(
                count_y > 120,
                "{label}: billboard must be visible looking +Y; got {count_y} green pixels"
            );
            assert_eq!(
                rebuilds_after_first, rebuilds_after_second,
                "{label}: camera yaw change must not rebuild sprite geometry"
            );
        }
    }
}
