//! GPU tests for the dynamic skinned-model pass and first-person viewmodel
//! pass (headless, synthetic fixtures — no game content).

use std::sync::Mutex;

use engine_core::scene::{Camera, MeshChunk, RenderScene, TextureData};
use engine_render::Renderer;
use engine_render::skinned::{
    SkinnedDraw, SkinnedEyeball, SkinnedFrame, SkinnedMaterial, SkinnedMeshData, SkinnedModelData,
    SkinnedPass, SkinnedVertex, viewmodel_clip_from_model, viewmodel_model_matrix,
};
use glam::{Mat4, Vec3};

/// GPU tests are serialized within this test binary (creating many wgpu
/// devices in parallel can livelock some Windows drivers).
static GPU_LOCK: Mutex<()> = Mutex::new(());

const SIZE: u32 = 64;

fn white_texture() -> TextureData {
    TextureData {
        name: "white".to_string(),
        width: 2,
        height: 2,
        rgba8: vec![255u8; 2 * 2 * 4],
        mips: Vec::new(),
    }
}

fn quad_mesh(material: SkinnedMaterial) -> SkinnedModelData {
    // Quad in the YZ plane (facing +X), 8x8 units, centred at the origin
    // before skinning/model transform.
    let corners = [
        [0.0f32, -4.0, -4.0],
        [0.0, 4.0, -4.0],
        [0.0, -4.0, 4.0],
        [0.0, 4.0, 4.0],
    ];
    let uvs = [[0.0f32, 1.0], [1.0, 1.0], [0.0, 0.0], [1.0, 0.0]];
    let vertices: Vec<SkinnedVertex> = corners
        .iter()
        .zip(uvs)
        .map(|(position, uv)| SkinnedVertex {
            position: *position,
            normal: [1.0, 0.0, 0.0],
            uv,
            bone_indices: [0, 0, 0, 0],
            bone_weights: [1.0, 0.0, 0.0, 0.0],
        })
        .collect();
    SkinnedModelData {
        name: "test-quad".to_string(),
        materials: vec![material],
        meshes: vec![SkinnedMeshData {
            body_part: 0,
            submodel: 0,
            vertices,
            indices: vec![0, 1, 2, 1, 3, 2],
            material_by_skin: vec![0],
            eyeball: None,
        }],
        num_skins: 1,
    }
}

fn camera() -> Camera {
    Camera {
        eye: Vec3::ZERO,
        forward: Vec3::X,
        up: Vec3::Z,
        fov_y_deg: 90.0,
        aspect: 1.0,
        znear: 1.0,
        zfar: 100.0,
    }
}

fn pixel(rgba: &[u8], width: u32, x: u32, y: u32) -> [u8; 4] {
    let idx = ((y * width + x) * 4) as usize;
    [rgba[idx], rgba[idx + 1], rgba[idx + 2], rgba[idx + 3]]
}

fn center_pixel(rgba: &[u8], width: u32, height: u32) -> [u8; 4] {
    pixel(rgba, width, width / 2, height / 2)
}

fn is_bright(p: [u8; 4]) -> bool {
    p[0] > 200 && p[1] > 200 && p[2] > 200
}

fn wall_scene() -> RenderScene {
    // A flat debug-coloured quad at x = 10 spanning the full view. Flat
    // chunks use `color` directly, so the centre pixel is strongly red
    // and NOT bright white.
    let chunk = MeshChunk {
        positions: vec![
            [10.0, -200.0, -200.0],
            [10.0, 200.0, -200.0],
            [10.0, -200.0, 200.0],
            [10.0, 200.0, 200.0],
        ],
        indices: vec![0, 1, 2, 1, 3, 2],
        color: [0.8, 0.05, 0.05],
        ..MeshChunk::default()
    };
    RenderScene {
        chunks: vec![chunk],
        ..RenderScene::default()
    }
}

#[test]
fn skinned_deformation_occlusion_and_viewmodel_depth_clear() {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut renderer = match Renderer::new_headless() {
        Ok(renderer) => renderer,
        Err(engine_render::RenderError::NoAdapter) => {
            println!("SKIP: no GPU adapter available");
            return;
        }
        Err(error) => panic!("headless renderer creation failed: {error}"),
    };
    let cam = camera();
    let empty_scene = RenderScene::default();
    let wall_scene = wall_scene();
    let particle_frame = engine_render::particles::ParticleFrame::default();

    let model = quad_mesh(SkinnedMaterial::opaque("white", white_texture()));
    let models = [model];

    // 1. Baseline: empty scene with no skinned draws = clear colour.
    let baseline = renderer
        .render_rgba_with_scene(
            &empty_scene,
            &cam,
            SIZE,
            SIZE,
            &particle_frame,
            &SkinnedFrame::default(),
            None,
        )
        .expect("baseline render");
    let clear = center_pixel(&baseline, SIZE, SIZE);
    assert!(
        !is_bright(clear),
        "clear pixel unexpectedly bright: {clear:?}"
    );

    // 2. A bone matrix that translates the quad far off-screen leaves the
    //    view centre as the clear colour.
    let identity_bones = [Mat4::from_translation(Vec3::new(20.0, 100.0, 0.0))];
    let draws = [SkinnedDraw {
        model: 0,
        skin: 0,
        bodygroups: &[],
        bone_matrices: &identity_bones,
        model_matrix: Mat4::IDENTITY,
        clip_from_model: None,
        pass: SkinnedPass::World,
        tint: [1.0, 1.0, 1.0],
        sun_scale: 0.0,
        fog: false,
    }];
    let frame = SkinnedFrame {
        models: &models,
        draws: &draws,
    };
    let img = renderer
        .render_rgba_with_scene(
            &empty_scene,
            &cam,
            SIZE,
            SIZE,
            &particle_frame,
            &frame,
            None,
        )
        .expect("identity skin render");
    assert_eq!(
        center_pixel(&img, SIZE, SIZE),
        clear,
        "off-screen skinned quad should not cover view centre"
    );
    let stats = renderer.skinned_stats();
    assert_eq!(stats.draws_prepared, 1);
    assert_eq!(stats.draws_world, 1);
    assert_eq!(stats.draws_viewmodel, 0);
    assert_eq!(stats.models_uploaded, 1, "first frame uploads one model");

    // 3. Translate the quad 20 units forward through its bone matrix:
    //    skinning deformation brings it into the centre of the view.
    let forward_bones = [Mat4::from_translation(Vec3::new(20.0, 0.0, 0.0))];
    let draws = [SkinnedDraw {
        model: 0,
        skin: 0,
        bodygroups: &[],
        bone_matrices: &forward_bones,
        model_matrix: Mat4::IDENTITY,
        clip_from_model: None,
        pass: SkinnedPass::World,
        tint: [1.0, 1.0, 1.0],
        sun_scale: 0.0,
        fog: false,
    }];
    let frame = SkinnedFrame {
        models: &models,
        draws: &draws,
    };
    let img = renderer
        .render_rgba_with_scene(
            &empty_scene,
            &cam,
            SIZE,
            SIZE,
            &particle_frame,
            &frame,
            None,
        )
        .expect("translated skin render");
    let skinned_pixel = center_pixel(&img, SIZE, SIZE);
    assert!(
        is_bright(skinned_pixel),
        "skinned quad should cover view centre: {skinned_pixel:?}"
    );
    // Reusing the same model data must hit the GPU model cache.
    assert_eq!(
        renderer.skinned_stats().models_uploaded,
        1,
        "unchanged model data should not re-upload"
    );

    // 4. World occlusion: a wall at x=10 sits in front of the world draw
    //    at x=20, so the centre pixel is the wall's red colour.
    let img = renderer
        .render_rgba_with_scene(&wall_scene, &cam, SIZE, SIZE, &particle_frame, &frame, None)
        .expect("world occlusion render");
    let wall_pixel = center_pixel(&img, SIZE, SIZE);
    assert!(
        wall_pixel[0] > wall_pixel[1] + 60 && !is_bright(wall_pixel),
        "world skinned draw must be occluded by the wall: {wall_pixel:?}"
    );

    // 5. Viewmodel pass clears depth: the same quad drawn as a viewmodel
    //    with the 54-degree camera-local projection appears over the wall
    //    even though the wall is closer in world space.
    let viewmodel_draws = [SkinnedDraw {
        model: 0,
        skin: 0,
        bodygroups: &[],
        bone_matrices: &forward_bones,
        model_matrix: viewmodel_model_matrix(&cam),
        clip_from_model: Some(viewmodel_clip_from_model(&cam, 54.0, 0.1, 64.0)),
        pass: SkinnedPass::Viewmodel,
        tint: [1.0, 1.0, 1.0],
        sun_scale: 0.0,
        fog: false,
    }];
    let vm_frame = SkinnedFrame {
        models: &models,
        draws: &viewmodel_draws,
    };
    let img = renderer
        .render_rgba_with_scene(
            &wall_scene,
            &cam,
            SIZE,
            SIZE,
            &particle_frame,
            &vm_frame,
            None,
        )
        .expect("viewmodel render");
    let vm_pixel = center_pixel(&img, SIZE, SIZE);
    assert!(
        is_bright(vm_pixel),
        "viewmodel draw should clear depth and appear over the wall: {vm_pixel:?}"
    );
    let stats = renderer.skinned_stats();
    assert_eq!(stats.draws_viewmodel, 1);
    assert_eq!(stats.draws_world, 0);

    // 6. Alpha-tested material with a fully transparent texture discards
    //    the quad; the wall shows through again.
    let transparent = TextureData {
        name: "transparent".to_string(),
        width: 1,
        height: 1,
        rgba8: vec![255, 255, 255, 0],
        mips: Vec::new(),
    };
    let cutout = quad_mesh(SkinnedMaterial {
        name: "cutout".to_string(),
        texture: transparent,
        alpha_test: 0.5,
        translucent: false,
        additive: false,
        iris: None,
    });
    let cutout_models = [cutout];
    let draws = [SkinnedDraw {
        model: 0,
        skin: 0,
        bodygroups: &[],
        bone_matrices: &forward_bones,
        model_matrix: viewmodel_model_matrix(&cam),
        clip_from_model: Some(viewmodel_clip_from_model(&cam, 54.0, 0.1, 64.0)),
        pass: SkinnedPass::Viewmodel,
        tint: [1.0, 1.0, 1.0],
        sun_scale: 0.0,
        fog: false,
    }];
    let frame = SkinnedFrame {
        models: &cutout_models,
        draws: &draws,
    };
    let img = renderer
        .render_rgba_with_scene(&wall_scene, &cam, SIZE, SIZE, &particle_frame, &frame, None)
        .expect("alpha-test render");
    let cutout_pixel = center_pixel(&img, SIZE, SIZE);
    assert!(
        cutout_pixel[0] > cutout_pixel[1] + 60 && !is_bright(cutout_pixel),
        "alpha-tested transparent texels must discard and reveal the wall: {cutout_pixel:?}"
    );

    // 7. Multiple instance draws in one frame each get their own uniform
    //    slot and bone range: left/right halves of the view show different
    //    tinted quads without cross-talk.
    let left_bones = [Mat4::from_translation(Vec3::new(20.0, 6.0, 0.0))];
    let right_bones = [Mat4::from_translation(Vec3::new(20.0, -6.0, 0.0))];
    let draws = [
        SkinnedDraw {
            model: 0,
            skin: 0,
            bodygroups: &[],
            bone_matrices: &left_bones,
            model_matrix: Mat4::IDENTITY,
            clip_from_model: None,
            pass: SkinnedPass::World,
            tint: [0.0, 1.0, 0.0],
            sun_scale: 0.0,
            fog: false,
        },
        SkinnedDraw {
            model: 0,
            skin: 0,
            bodygroups: &[],
            bone_matrices: &right_bones,
            model_matrix: Mat4::IDENTITY,
            clip_from_model: None,
            pass: SkinnedPass::World,
            tint: [0.0, 0.0, 1.0],
            sun_scale: 0.0,
            fog: false,
        },
    ];
    let frame = SkinnedFrame {
        models: &models,
        draws: &draws,
    };
    let img = renderer
        .render_rgba_with_scene(
            &empty_scene,
            &cam,
            SIZE,
            SIZE,
            &particle_frame,
            &frame,
            None,
        )
        .expect("multi-instance render");
    // Camera looks +X with up +Z, so +Y (world left) is on screen right?
    // right = forward x up = X x Z = -Y, so +Y maps to screen left.
    let left_side = pixel(&img, SIZE, SIZE * 35 / 100, SIZE / 2);
    let right_side = pixel(&img, SIZE, SIZE * 65 / 100, SIZE / 2);
    assert!(
        left_side[1] > 200 && left_side[2] < 40 && left_side[0] < 40,
        "left half should be the green (+Y) quad: {left_side:?}"
    );
    assert!(
        right_side[2] > 200 && right_side[1] < 40 && right_side[0] < 40,
        "right half should be the blue (-Y) quad: {right_side:?}"
    );
    let stats = renderer.skinned_stats();
    assert_eq!(stats.draws_world, 2);
    assert_eq!(stats.draws_prepared, 2);
}

#[test]
fn skinned_eye_iris_projection_and_fallback() {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut renderer = match Renderer::new_headless() {
        Ok(renderer) => renderer,
        Err(engine_render::RenderError::NoAdapter) => {
            println!("SKIP: no GPU adapter available");
            return;
        }
        Err(error) => panic!("headless renderer creation failed: {error}"),
    };
    let cam = camera();
    let empty_scene = RenderScene::default();
    let particles = engine_render::particles::ParticleFrame::default();
    let forward_bones = [Mat4::from_translation(Vec3::new(20.0, 0.0, 0.0))];
    let eyeball = SkinnedEyeball {
        bone: 0,
        origin: [0.0, 0.0, 0.0],
        up: [0.0, 0.0, 1.0],
        forward: [1.0, 0.0, 0.0],
        iris_scale: 2.0,
        z_offset: 0.0,
        radius: 1.0,
    };
    let iris_texture = |alpha: u8| TextureData {
        name: format!("test-iris-{alpha}"),
        width: 2,
        height: 2,
        rgba8: [220u8, 30, 20, alpha].repeat(2 * 2),
        mips: Vec::new(),
    };
    let make_model = |name: &str, iris: Option<TextureData>, eye: Option<SkinnedEyeball>| {
        let mut model = quad_mesh(SkinnedMaterial {
            name: format!("{name}-mat"),
            texture: white_texture(),
            alpha_test: 0.0,
            translucent: false,
            additive: false,
            iris,
        });
        model.name = name.to_string();
        model.meshes[0].eyeball = eye;
        model
    };
    let render = |renderer: &mut Renderer, model: SkinnedModelData| -> [u8; 4] {
        let models = [model];
        let draws = [SkinnedDraw {
            model: 0,
            skin: 0,
            bodygroups: &[],
            bone_matrices: &forward_bones,
            model_matrix: Mat4::IDENTITY,
            clip_from_model: None,
            pass: SkinnedPass::World,
            tint: [1.0, 1.0, 1.0],
            sun_scale: 0.0,
            fog: false,
        }];
        let frame = SkinnedFrame {
            models: &models,
            draws: &draws,
        };
        let img = renderer
            .render_rgba_with_scene(&empty_scene, &cam, SIZE, SIZE, &particles, &frame, None)
            .expect("eye render");
        center_pixel(&img, SIZE, SIZE)
    };

    // Eyeball mesh + opaque red iris: the view-projected iris overlays the
    // white base texture.
    let eye_pixel = render(
        &mut renderer,
        make_model("eye", Some(iris_texture(255)), Some(eyeball)),
    );
    assert!(
        eye_pixel[0] > 120 && eye_pixel[1] < 100 && eye_pixel[2] < 100,
        "iris should tint the eye surface red: {eye_pixel:?}"
    );

    // Missing iris texture / missing eyeball metadata falls back to the base
    // texture instead of rendering black.
    let no_iris = render(
        &mut renderer,
        make_model("eye-no-iris", None, Some(eyeball)),
    );
    assert!(
        is_bright(no_iris),
        "missing iris must keep base visible: {no_iris:?}"
    );
    let no_eye = render(
        &mut renderer,
        make_model("eye-no-eye", Some(iris_texture(255)), None),
    );
    assert!(
        is_bright(no_eye),
        "missing eyeball metadata must keep base: {no_eye:?}"
    );

    // Transparent iris texels composite by alpha and leave the base visible.
    let transparent = render(
        &mut renderer,
        make_model("eye-transparent", Some(iris_texture(0)), Some(eyeball)),
    );
    assert!(
        is_bright(transparent),
        "transparent iris alpha should preserve base: {transparent:?}"
    );
}
