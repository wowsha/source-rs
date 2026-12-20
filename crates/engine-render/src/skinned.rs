//! Dynamic skinned-model pass (NPCs and first-person viewmodels).
//!
//! Kept in its own module (with `skinned.wgsl`) so the static scene cache
//! in `lib.rs` stays intact: `lib.rs` only constructs one
//! [`SkinnedRenderer`], calls [`SkinnedRenderer::prepare_frame`] and encodes
//! [`SkinnedRenderer::encode_world_pass`] / [`SkinnedRenderer::encode_viewmodel_pass`].
//!
//! # Inputs
//!
//! The host passes a [`SkinnedFrame`] of CPU model data ([`SkinnedModelData`],
//! GPU buffers/textures cached by content signature) and per-frame draws
//! ([`SkinnedDraw`]). Each draw carries model-space skinning matrices
//! (`world_from_bone * pose_to_bone`, e.g. from `engine-anim`), a model →
//! world matrix, optional clip-space override (viewmodel projection), pass
//! selector, ambient tint and sun scale.
//!
//! # Pass order
//!
//! * [`SkinnedPass::World`] draws are encoded after the static scene passes
//!   and before particles: colour Load, depth Load (test/write), opaque
//!   first then blended/additive with depth-write off.
//! * [`SkinnedPass::Viewmodel`] draws are encoded after particles and
//!   before UI: colour Load, depth **cleared** (`LoadOp::Clear(1.0)`) so the
//!   viewmodel has its own depth range and never clips into world
//!   geometry. Hosts supply a separate `clip_from_model` (e.g.
//!   [`viewmodel_clip_from_model`], 54° FOV) and camera-local model basis.
//!
//! # Bind groups
//!
//! 0 = shared scene camera uniform (same layout object as the rest of the
//! renderer; only sun/fog/exposure fields are read), 1 = material base
//! texture + sampler + iris overlay texture, 2 = per-draw uniform (dynamic
//! offset), 3 = bone matrix storage buffer (`array<mat4x4<f32>>`).

use std::num::NonZeroU64;

use bytemuck::{Pod, Zeroable};
use engine_core::scene::{Camera, TextureData};
use glam::{Mat4, Vec3, Vec4};
use wgpu::util::DeviceExt;

/// Which render pass a skinned draw belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SkinnedPass {
    World,
    Viewmodel,
}

/// Interleaved skinned vertex uploaded to the GPU. Matches `skinned.wgsl`
/// locations 0..=4.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct SkinnedVertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
    /// Indices into the draw's `bone_matrices` slice (max four
    /// influences; unused slots are zero-weight).
    pub bone_indices: [u16; 4],
    pub bone_weights: [f32; 4],
}

/// Decoded material for a skinned mesh.
#[derive(Clone, Debug)]
pub struct SkinnedMaterial {
    pub name: String,
    pub texture: TextureData,
    /// Alpha-test threshold (`$alphatest` reference); 0 disables discard.
    pub alpha_test: f32,
    /// `$translucent`: alpha blend, no depth write.
    pub translucent: bool,
    /// `$additive`: additive blend, no depth write.
    pub additive: bool,
    /// Optional iris/pupil overlay texture for eye-shader materials
    /// (`$iris` / EyeRefract fallback). Sampled with a view-projected iris
    /// transform on eyeball meshes.
    pub iris: Option<TextureData>,
}

impl SkinnedMaterial {
    pub fn opaque(name: impl Into<String>, texture: TextureData) -> Self {
        Self {
            name: name.into(),
            texture,
            alpha_test: 0.0,
            translucent: false,
            additive: false,
            iris: None,
        }
    }
}

/// Eyeball metadata attached to an eyeball mesh. Vectors are in model bind
/// space; the bone's skinning matrix carries them with the animated head.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SkinnedEyeball {
    /// Eyeball bone index into the draw's `bone_matrices`.
    pub bone: u16,
    /// Eye center in model bind space.
    pub origin: [f32; 3],
    /// Eye up direction in model bind space.
    pub up: [f32; 3],
    /// Eye forward direction in model bind space.
    pub forward: [f32; 3],
    /// Source `iris_scale` (view-projected iris texture scale).
    pub iris_scale: f32,
    /// Source `zoffset` (horizontal gaze offset).
    pub z_offset: f32,
    /// Source eyeball radius in model units.
    pub radius: f32,
}

/// One skinned mesh (body-part/submodel identity + per-skin material
/// slots).
#[derive(Clone, Debug, Default)]
pub struct SkinnedMeshData {
    pub body_part: u16,
    pub submodel: u16,
    pub vertices: Vec<SkinnedVertex>,
    pub indices: Vec<u32>,
    /// Material index into [`SkinnedModelData::materials`] for each skin
    /// family (missing entries fall back to slot 0).
    pub material_by_skin: Vec<u32>,
    /// Present for eyeball surface meshes (`materialtype == eyeball`).
    pub eyeball: Option<SkinnedEyeball>,
}

/// CPU-side skinned model handed to the renderer each frame. GPU geometry
/// and material textures are cached by a cheap structural signature (model
/// name, material names/texture sizes, mesh counts, bodyparts/submodels,
/// vertex/index counts and skin material slots), so hosts keep the data
/// stable across frames without re-uploading. Change the model name or
/// counts when replacing geometry contents with the same dimensions.
#[derive(Clone, Debug, Default)]
pub struct SkinnedModelData {
    pub name: String,
    pub materials: Vec<SkinnedMaterial>,
    pub meshes: Vec<SkinnedMeshData>,
    /// Number of skin families (`<= 0` is treated as 1).
    pub num_skins: usize,
}

impl SkinnedModelData {
    pub fn effective_skins(&self) -> usize {
        self.num_skins.max(1)
    }

    fn signature(&self) -> u64 {
        // FNV-1a over structural fields, material identities and texture
        // sizes (the particles module uses the same cheap signature idea
        // for its material cache; identical consecutive frames stay hot).
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        let mut mix = |bytes: &[u8]| {
            for &b in bytes {
                hash ^= u64::from(b);
                hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
            }
        };
        mix(self.name.as_bytes());
        mix(&(self.materials.len() as u64).to_le_bytes());
        for mat in &self.materials {
            mix(mat.name.as_bytes());
            mix(&mat.texture.width.to_le_bytes());
            mix(&mat.texture.height.to_le_bytes());
            mix(&(mat.texture.rgba8.len() as u64).to_le_bytes());
            mix(&mat.alpha_test.to_bits().to_le_bytes());
            mix(&[u8::from(mat.translucent), u8::from(mat.additive)]);
            match &mat.iris {
                Some(iris) => {
                    mix(&[1]);
                    mix(iris.name.as_bytes());
                    mix(&iris.width.to_le_bytes());
                    mix(&iris.height.to_le_bytes());
                    mix(&(iris.rgba8.len() as u64).to_le_bytes());
                }
                None => mix(&[0]),
            }
        }
        mix(&(self.meshes.len() as u64).to_le_bytes());
        for mesh in &self.meshes {
            mix(&mesh.body_part.to_le_bytes());
            mix(&mesh.submodel.to_le_bytes());
            mix(&(mesh.vertices.len() as u64).to_le_bytes());
            mix(&(mesh.indices.len() as u64).to_le_bytes());
            mix(&(mesh.material_by_skin.len() as u64).to_le_bytes());
            for &m in &mesh.material_by_skin {
                mix(&m.to_le_bytes());
            }
            match &mesh.eyeball {
                Some(eye) => {
                    mix(&[1]);
                    mix(&eye.bone.to_le_bytes());
                    for v in eye
                        .origin
                        .into_iter()
                        .chain(eye.up)
                        .chain(eye.forward)
                        .chain([eye.iris_scale, eye.z_offset, eye.radius])
                    {
                        mix(&v.to_bits().to_le_bytes());
                    }
                }
                None => mix(&[0]),
            }
        }
        mix(&(self.effective_skins() as u64).to_le_bytes());
        hash
    }
}

/// One per-frame skinned draw.
pub struct SkinnedDraw<'a> {
    /// Index into [`SkinnedFrame::models`].
    pub model: usize,
    /// Skin family index (clamped to the model's skin count).
    pub skin: u32,
    /// Selected submodel per body part (`bodygroups[body_part]`, missing
    /// entries select submodel 0).
    pub bodygroups: &'a [u8],
    /// Model-space skinning matrices (`world_from_bone * pose_to_bone`),
    /// one per bone of the model.
    pub bone_matrices: &'a [Mat4],
    /// Model → world transform (used for world-space lighting/fog in both
    /// passes and for the world clip projection when `clip_from_model` is
    /// `None`).
    pub model_matrix: Mat4,
    /// Explicit clip-from-model matrix (viewmodel projection). `None`
    /// uses the scene camera's view-projection with `model_matrix`.
    pub clip_from_model: Option<Mat4>,
    pub pass: SkinnedPass,
    /// Ambient light tint (linear RGB) multiplied with the base texture.
    pub tint: [f32; 3],
    /// Multiplier on the scene sun's wrapped diffuse term (0 = unlit).
    pub sun_scale: f32,
    /// Apply scene fog (world) or skip (viewmodel).
    pub fog: bool,
}

/// All skinned content for one frame.
#[derive(Default)]
pub struct SkinnedFrame<'a> {
    pub models: &'a [SkinnedModelData],
    pub draws: &'a [SkinnedDraw<'a>],
}

/// Default vertical FOV of the viewmodel pass (Source `viewmodel_fov 54`).
pub const DEFAULT_VIEWMODEL_FOV_DEG: f32 = 54.0;

fn camera_orthonormal(camera: &Camera) -> (glam::Vec3, glam::Vec3, glam::Vec3) {
    let sanitize = |v: glam::Vec3| {
        if v.is_finite() { v } else { glam::Vec3::X }
    };
    let raw_forward = sanitize(camera.forward);
    let forward = if raw_forward.length_squared() > 1e-12 {
        raw_forward.normalize()
    } else {
        glam::Vec3::X
    };
    let raw_up = sanitize(camera.up);
    let mut right = forward.cross(raw_up);
    if right.length_squared() <= 1e-12 {
        right = forward.cross(glam::Vec3::Z);
        if right.length_squared() <= 1e-12 {
            right = forward.cross(glam::Vec3::X);
        }
    }
    let right = if right.length_squared() > 1e-12 {
        right.normalize()
    } else {
        glam::Vec3::NEG_Y
    };
    let up = right.cross(forward).normalize();
    (forward, right, up)
}

/// Rotation-only basis mapping camera-local model space (+X forward,
/// +Y left, +Z up) into camera-relative axes (no translation).
pub fn viewmodel_basis(camera: &Camera) -> Mat4 {
    let (forward, right, up) = camera_orthonormal(camera);
    let left = -right;
    Mat4::from_cols(
        forward.extend(0.0),
        left.extend(0.0),
        up.extend(0.0),
        Vec4::new(0.0, 0.0, 0.0, 1.0),
    )
}

/// Model → world matrix for camera-local viewmodels: origin at the eye,
/// model +X along the view forward, +Y to the view left, +Z along view up.
pub fn viewmodel_model_matrix(camera: &Camera) -> Mat4 {
    let basis = viewmodel_basis(camera);
    Mat4::from_translation(camera.eye) * basis
}

/// Clip-from-model matrix for camera-local viewmodel poses: perspective
/// projection with its own FOV/near/far applied to the camera basis.
/// Model space (+X forward, +Y left, +Z up, origin at the eye) maps
/// directly to clip space, independent of scene depth.
pub fn viewmodel_clip_from_model(camera: &Camera, fov_y_deg: f32, znear: f32, zfar: f32) -> Mat4 {
    let fov = if fov_y_deg.is_finite() && fov_y_deg > 0.0 && fov_y_deg < 179.0 {
        fov_y_deg
    } else {
        DEFAULT_VIEWMODEL_FOV_DEG
    };
    let aspect = if camera.aspect.is_finite() && camera.aspect > 0.0 {
        camera.aspect
    } else {
        1.0
    };
    let near = if znear.is_finite() && znear > 0.0 {
        znear
    } else {
        0.1
    };
    let far = if zfar.is_finite() && zfar > near {
        zfar
    } else {
        near + 64.0
    };
    let proj = glam::camera::rh::proj::directx::perspective(fov.to_radians(), aspect, near, far);
    // Fixed view-relative model basis: model +X (forward) → view -Z,
    // model +Y (left) → view -X, model +Z (up) → view +Y.
    let view_basis = Mat4::from_cols(
        Vec4::new(0.0, 0.0, -1.0, 0.0),
        Vec4::new(-1.0, 0.0, 0.0, 0.0),
        Vec4::new(0.0, 1.0, 0.0, 0.0),
        Vec4::new(0.0, 0.0, 0.0, 1.0),
    );
    proj * view_basis
}

/// Per-draw uniform block (160 bytes; WGSL `DrawUniform`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct DrawUniform {
    clip_from_model: [f32; 16],
    world_from_model: [f32; 16],
    /// rgb ambient tint, w = sun scale.
    tint_sun: [f32; 4],
    /// x alpha test, y fog enabled (1/0), z bone base offset, w bone count.
    params: [f32; 4],
    /// rgb world-space eyeball center, w = iris scale (0 disables).
    eye_origin_scale: [f32; 4],
    /// rgb world-space eyeball up, w = gaze zoffset.
    eye_up_offset: [f32; 4],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BlendKind {
    Opaque,
    Translucent,
    Additive,
}

impl BlendKind {
    fn from_material(mat: &SkinnedMaterial) -> Self {
        if mat.additive {
            BlendKind::Additive
        } else if mat.translucent {
            BlendKind::Translucent
        } else {
            BlendKind::Opaque
        }
    }
}

struct GpuMesh {
    vertex_buffer: wgpu::Buffer,
    index_buffer: wgpu::Buffer,
    index_count: u32,
    body_part: u16,
    submodel: u16,
    material_by_skin: Vec<u32>,
    eyeball: Option<SkinnedEyeball>,
}

struct GpuMaterial {
    bind_group: wgpu::BindGroup,
    #[allow(dead_code)]
    texture: super::UploadedTexture,
    #[allow(dead_code)]
    iris_texture: Option<super::UploadedTexture>,
    #[allow(dead_code)]
    name: String,
    alpha_test: f32,
    blend: BlendKind,
    has_iris: bool,
}

struct GpuModel {
    signature: u64,
    meshes: Vec<GpuMesh>,
    materials: Vec<GpuMaterial>,
    num_skins: usize,
}

struct PreparedDraw {
    model: usize,
    mesh: usize,
    material: usize,
    uniform_slot: u32,
    blend: BlendKind,
    pass: SkinnedPass,
}

/// Counters for diagnostics/tests.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SkinnedStats {
    pub models_uploaded: u64,
    pub materials_uploaded: u64,
    pub draws_prepared: usize,
    pub draws_world: usize,
    pub draws_viewmodel: usize,
}

/// Skinned-model renderer state owned by [`super::Renderer`] /
/// [`super::WindowRenderer`].
pub struct SkinnedRenderer {
    material_layout: wgpu::BindGroupLayout,
    draw_uniform_layout: wgpu::BindGroupLayout,
    bone_layout: wgpu::BindGroupLayout,
    opaque_pipeline: wgpu::RenderPipeline,
    translucent_pipeline: wgpu::RenderPipeline,
    additive_pipeline: wgpu::RenderPipeline,
    sampler: wgpu::Sampler,
    draw_stride: usize,
    uniform_buffer: wgpu::Buffer,
    uniform_capacity: usize,
    uniform_bind_group: wgpu::BindGroup,
    bone_buffer: wgpu::Buffer,
    bone_capacity: usize,
    bone_bind_group: wgpu::BindGroup,
    models: Vec<Option<GpuModel>>,
    model_signatures: Vec<u64>,
    draws: Vec<PreparedDraw>,
    bones_gpu: Vec<[f32; 16]>,
    uniform_bytes: Vec<u8>,
    stats: SkinnedStats,
}

const DRAW_UNIFORM_SIZE: u64 = size_of::<DrawUniform>() as u64;
const BONE_MATRIX_SIZE: u64 = 64;

/// Resolve an eyeball's bind-space origin/up through the draw's bone and
/// model matrices for the fragment shader's iris projection. Returns zeros
/// (eye shading disabled) when no iris material or valid bone is present.
fn eye_uniform_values(
    eyeball: Option<SkinnedEyeball>,
    has_iris: bool,
    bone_matrices: &[Mat4],
    model_matrix: Mat4,
) -> ([f32; 4], [f32; 4]) {
    let disabled = ([0.0f32; 4], [0.0f32; 4]);
    if !has_iris {
        return disabled;
    }
    let Some(eye) = eyeball else {
        return disabled;
    };
    let Some(bone) = bone_matrices.get(usize::from(eye.bone)) else {
        return disabled;
    };
    let model_origin = bone.transform_point3(Vec3::from_array(eye.origin));
    let model_up = bone.transform_vector3(Vec3::from_array(eye.up));
    if !model_origin.is_finite() || !model_up.is_finite() {
        return disabled;
    }
    let world_origin = model_matrix.transform_point3(model_origin);
    let mut world_up = model_matrix.transform_vector3(model_up);
    if !world_origin.is_finite() || !world_up.is_finite() {
        return disabled;
    }
    world_up = if world_up.length_squared() > 1e-12 {
        world_up.normalize()
    } else {
        let fallback = model_matrix.transform_vector3(Vec3::Z);
        if fallback.is_finite() && fallback.length_squared() > 1e-12 {
            fallback.normalize()
        } else {
            Vec3::Z
        }
    };
    let iris_scale = if eye.iris_scale.is_finite() && eye.iris_scale > 1e-4 {
        eye.iris_scale
    } else {
        1.0
    };
    let z_offset = if eye.z_offset.is_finite() {
        eye.z_offset
    } else {
        0.0
    };
    (
        [world_origin.x, world_origin.y, world_origin.z, iris_scale],
        [world_up.x, world_up.y, world_up.z, z_offset],
    )
}

fn align_up(value: usize, alignment: usize) -> usize {
    if alignment <= 1 {
        value
    } else {
        value.div_ceil(alignment) * alignment
    }
}

fn blend_state(kind: BlendKind) -> Option<wgpu::BlendState> {
    match kind {
        BlendKind::Opaque => None,
        BlendKind::Translucent => Some(wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::SrcAlpha,
                dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                operation: wgpu::BlendOperation::Add,
            },
        }),
        BlendKind::Additive => Some(wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::Zero,
                operation: wgpu::BlendOperation::Add,
            },
        }),
    }
}

impl SkinnedRenderer {
    pub(crate) fn new(
        device: &wgpu::Device,
        color_format: wgpu::TextureFormat,
        uniform_layout: &wgpu::BindGroupLayout,
    ) -> Self {
        let material_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("engine-render:skinned-material-layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let draw_uniform_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("engine-render:skinned-draw-layout"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: NonZeroU64::new(DRAW_UNIFORM_SIZE),
                    },
                    count: None,
                }],
            });
        let bone_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("engine-render:skinned-bone-layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: NonZeroU64::new(BONE_MATRIX_SIZE),
                },
                count: None,
            }],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("engine-render:skinned-pipeline-layout"),
            bind_group_layouts: &[
                Some(uniform_layout),
                Some(&material_layout),
                Some(&draw_uniform_layout),
                Some(&bone_layout),
            ],
            immediate_size: 0,
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("engine-render:skinned"),
            source: wgpu::ShaderSource::Wgsl(
                format!(
                    "{}\n{}",
                    include_str!("scene_common.wgsl"),
                    include_str!("skinned.wgsl")
                )
                .into(),
            ),
        });
        let opaque_pipeline = build_pipeline(
            device,
            &pipeline_layout,
            &shader,
            color_format,
            "engine-render:skinned-opaque-pipeline",
            BlendKind::Opaque,
        );
        let translucent_pipeline = build_pipeline(
            device,
            &pipeline_layout,
            &shader,
            color_format,
            "engine-render:skinned-translucent-pipeline",
            BlendKind::Translucent,
        );
        let additive_pipeline = build_pipeline(
            device,
            &pipeline_layout,
            &shader,
            color_format,
            "engine-render:skinned-additive-pipeline",
            BlendKind::Additive,
        );
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("engine-render:skinned-sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            address_mode_w: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            lod_min_clamp: 0.0,
            lod_max_clamp: 0.0,
            compare: None,
            anisotropy_clamp: 1,
            border_color: None,
        });
        let alignment = device.limits().min_uniform_buffer_offset_alignment.max(1) as usize;
        let draw_stride = align_up(DRAW_UNIFORM_SIZE as usize, alignment).max(alignment);
        let uniform_capacity = 8usize;
        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("engine-render:skinned-draw-uniforms"),
            size: (uniform_capacity * draw_stride) as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let uniform_bind_group =
            make_uniform_bind_group(device, &draw_uniform_layout, &uniform_buffer);
        let bone_capacity = 64usize;
        let bone_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("engine-render:skinned-bones"),
            size: bone_capacity as u64 * BONE_MATRIX_SIZE,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bone_bind_group = make_bone_bind_group(device, &bone_layout, &bone_buffer);
        Self {
            material_layout,
            draw_uniform_layout,
            bone_layout,
            opaque_pipeline,
            translucent_pipeline,
            additive_pipeline,
            sampler,
            draw_stride,
            uniform_buffer,
            uniform_capacity,
            uniform_bind_group,
            bone_buffer,
            bone_capacity,
            bone_bind_group,
            models: Vec::new(),
            model_signatures: Vec::new(),
            draws: Vec::new(),
            bones_gpu: Vec::new(),
            uniform_bytes: Vec::new(),
            stats: SkinnedStats::default(),
        }
    }

    pub fn stats(&self) -> SkinnedStats {
        self.stats
    }

    pub fn has_draws(&self) -> bool {
        !self.draws.is_empty()
    }

    fn build_material(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        mat: &SkinnedMaterial,
    ) -> GpuMaterial {
        let uploaded = super::upload_rgba8(
            device,
            queue,
            mat.texture.width,
            mat.texture.height,
            &mat.texture.rgba8,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            "engine-render:skinned-material",
        )
        .or_else(|| {
            // Invalid texture data: bind a 1x1 white fallback so the draw
            // still renders instead of failing pipeline validation.
            super::upload_rgba8(
                device,
                queue,
                1,
                1,
                &[255, 255, 255, 255],
                wgpu::TextureFormat::Rgba8UnormSrgb,
                "engine-render:skinned-material-fallback",
            )
        })
        .expect("1x1 fallback texture must upload");
        let iris_texture = mat.iris.as_ref().and_then(|iris| {
            super::upload_rgba8(
                device,
                queue,
                iris.width,
                iris.height,
                &iris.rgba8,
                wgpu::TextureFormat::Rgba8UnormSrgb,
                "engine-render:skinned-eye-iris",
            )
        });
        let iris_view = iris_texture
            .as_ref()
            .map(|tex| &tex.view)
            .unwrap_or(&uploaded.view);
        let has_iris = iris_texture.is_some();
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("engine-render:skinned-material-bind-group"),
            layout: &self.material_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&uploaded.view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(iris_view),
                },
            ],
        });
        let alpha_test = if mat.alpha_test.is_finite() {
            mat.alpha_test.clamp(0.0, 1.0)
        } else {
            0.0
        };
        GpuMaterial {
            bind_group,
            texture: uploaded,
            iris_texture,
            name: mat.name.clone(),
            alpha_test,
            blend: BlendKind::from_material(mat),
            has_iris,
        }
    }

    fn build_model(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        data: &SkinnedModelData,
        signature: u64,
    ) -> GpuModel {
        let materials: Vec<GpuMaterial> = data
            .materials
            .iter()
            .map(|mat| self.build_material(device, queue, mat))
            .collect();
        self.stats.models_uploaded += 1;
        self.stats.materials_uploaded += materials.len() as u64;
        let mut meshes = Vec::with_capacity(data.meshes.len());
        for mesh in &data.meshes {
            if mesh.vertices.is_empty() || mesh.indices.is_empty() {
                continue;
            }
            let vertex_count = mesh.vertices.len();
            // Drop triangles with out-of-range indices instead of issuing an
            // invalid GPU draw.
            let mut indices: Vec<u32> = Vec::with_capacity(mesh.indices.len());
            for tri in mesh.indices.chunks_exact(3) {
                if tri.iter().all(|&i| (i as usize) < vertex_count) {
                    indices.extend_from_slice(tri);
                }
            }
            if indices.is_empty() {
                continue;
            }
            let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("engine-render:skinned-vertices"),
                contents: bytemuck::cast_slice(&mesh.vertices),
                usage: wgpu::BufferUsages::VERTEX,
            });
            let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("engine-render:skinned-indices"),
                contents: bytemuck::cast_slice(&indices),
                usage: wgpu::BufferUsages::INDEX,
            });
            meshes.push(GpuMesh {
                vertex_buffer,
                index_buffer,
                index_count: indices.len() as u32,
                body_part: mesh.body_part,
                submodel: mesh.submodel,
                material_by_skin: mesh.material_by_skin.clone(),
                eyeball: mesh.eyeball,
            });
        }
        GpuModel {
            signature,
            meshes,
            materials,
            num_skins: data.effective_skins(),
        }
    }

    fn ensure_uniform_capacity(&mut self, device: &wgpu::Device, slots: usize) {
        if slots <= self.uniform_capacity {
            return;
        }
        let capacity = slots.next_power_of_two().max(8);
        self.uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("engine-render:skinned-draw-uniforms"),
            size: (capacity * self.draw_stride) as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.uniform_bind_group =
            make_uniform_bind_group(device, &self.draw_uniform_layout, &self.uniform_buffer);
        self.uniform_capacity = capacity;
    }

    fn ensure_bone_capacity(&mut self, device: &wgpu::Device, bones: usize) {
        if bones <= self.bone_capacity {
            return;
        }
        let capacity = bones.next_power_of_two().max(64);
        self.bone_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("engine-render:skinned-bones"),
            size: capacity as u64 * BONE_MATRIX_SIZE,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.bone_bind_group = make_bone_bind_group(device, &self.bone_layout, &self.bone_buffer);
        self.bone_capacity = capacity;
    }

    /// Upload changed models/materials and prepare per-draw uniforms and
    /// the bone storage buffer for `frame`. Must be called before encoding
    /// the frame.
    pub fn prepare_frame(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        frame: &SkinnedFrame<'_>,
        camera: &Camera,
    ) {
        self.draws.clear();
        self.bones_gpu.clear();
        self.stats.draws_prepared = 0;
        self.stats.draws_world = 0;
        self.stats.draws_viewmodel = 0;
        if frame.draws.is_empty() {
            return;
        }

        // Sync GPU models: rebuild when the structural signature changes.
        let signatures: Vec<u64> = frame
            .models
            .iter()
            .map(SkinnedModelData::signature)
            .collect();
        if self.model_signatures != signatures {
            self.model_signatures = signatures.clone();
        }
        while self.models.len() < signatures.len() {
            self.models.push(None);
        }
        self.models.truncate(signatures.len());
        for (i, model) in frame.models.iter().enumerate() {
            let need_build = match &self.models[i] {
                Some(gpu) => gpu.signature != signatures[i],
                None => true,
            };
            if need_build {
                let gpu = self.build_model(device, queue, model, signatures[i]);
                self.models[i] = Some(gpu);
            }
        }

        let view_proj = camera.view_proj();
        let mut uniform_slots = 0usize;
        for draw in frame.draws {
            let Some(gpu_model) = self.models.get(draw.model).and_then(Option::as_ref) else {
                continue;
            };
            if gpu_model.meshes.is_empty() || gpu_model.materials.is_empty() {
                continue;
            }
            let clip_from_model = draw
                .clip_from_model
                .unwrap_or_else(|| view_proj * draw.model_matrix);
            let skin = (draw.skin as usize).min(gpu_model.num_skins.saturating_sub(1));
            let fog_flag = if draw.fog { 1.0 } else { 0.0 };
            let tint = [
                if draw.tint[0].is_finite() {
                    draw.tint[0]
                } else {
                    0.0
                },
                if draw.tint[1].is_finite() {
                    draw.tint[1]
                } else {
                    0.0
                },
                if draw.tint[2].is_finite() {
                    draw.tint[2]
                } else {
                    0.0
                },
                if draw.sun_scale.is_finite() {
                    draw.sun_scale
                } else {
                    0.0
                },
            ];
            // One bone slice per draw is appended once; every mesh draw
            // below reuses the same offset.
            let bone_offset = self.bones_gpu.len();
            if !draw.bone_matrices.is_empty() {
                self.bones_gpu.reserve(draw.bone_matrices.len());
                for m in draw.bone_matrices {
                    let mut cols = m.to_cols_array();
                    if !cols.iter().all(|v| v.is_finite()) {
                        cols = Mat4::IDENTITY.to_cols_array();
                    }
                    self.bones_gpu.push(cols);
                }
            }
            let bone_count = draw.bone_matrices.len();
            for (mesh_idx, mesh) in gpu_model.meshes.iter().enumerate() {
                let selected = draw
                    .bodygroups
                    .get(usize::from(mesh.body_part))
                    .copied()
                    .unwrap_or(0);
                if mesh.submodel != u16::from(selected) {
                    continue;
                }
                let material_idx = mesh
                    .material_by_skin
                    .get(skin)
                    .or_else(|| mesh.material_by_skin.first())
                    .copied()
                    .unwrap_or(0) as usize;
                let Some(material) = gpu_model.materials.get(material_idx) else {
                    continue;
                };
                let (eye_origin_scale, eye_up_offset) = eye_uniform_values(
                    mesh.eyeball,
                    material.has_iris,
                    draw.bone_matrices,
                    draw.model_matrix,
                );
                let uniform = DrawUniform {
                    clip_from_model: clip_from_model.to_cols_array(),
                    world_from_model: draw.model_matrix.to_cols_array(),
                    tint_sun: tint,
                    params: [
                        material.alpha_test,
                        fog_flag,
                        bone_offset as f32,
                        bone_count as f32,
                    ],
                    eye_origin_scale,
                    eye_up_offset,
                };
                let slot = uniform_slots;
                uniform_slots += 1;
                let stride = self.draw_stride;
                let needed = (slot + 1) * stride;
                if self.uniform_bytes.len() < needed {
                    self.uniform_bytes.resize(needed, 0);
                }
                let start = slot * stride;
                let end = start + size_of::<DrawUniform>();
                self.uniform_bytes[start..end].copy_from_slice(bytemuck::bytes_of(&uniform));
                self.draws.push(PreparedDraw {
                    model: draw.model,
                    mesh: mesh_idx,
                    material: material_idx,
                    uniform_slot: slot as u32,
                    blend: material.blend,
                    pass: draw.pass,
                });
                match draw.pass {
                    SkinnedPass::World => self.stats.draws_world += 1,
                    SkinnedPass::Viewmodel => self.stats.draws_viewmodel += 1,
                }
            }
        }
        self.stats.draws_prepared = self.draws.len();
        if self.draws.is_empty() {
            return;
        }
        // Keep the storage buffer non-empty even for draws with no bones.
        if self.bones_gpu.is_empty() {
            self.bones_gpu.push(Mat4::IDENTITY.to_cols_array());
        }
        self.ensure_uniform_capacity(device, uniform_slots.max(1));
        self.ensure_bone_capacity(device, self.bones_gpu.len());
        self.uniform_bytes
            .truncate(uniform_slots * self.draw_stride);
        if !self.uniform_bytes.is_empty() {
            queue.write_buffer(&self.uniform_buffer, 0, &self.uniform_bytes);
        }
        queue.write_buffer(&self.bone_buffer, 0, bytemuck::cast_slice(&self.bones_gpu));
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_draw_list(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        color_view: &wgpu::TextureView,
        depth_view: &wgpu::TextureView,
        uniform_bind_group: &wgpu::BindGroup,
        indices: &[usize],
        depth_clear: bool,
        label: &'static str,
    ) {
        if indices.is_empty() {
            return;
        }
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some(label),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: color_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: if depth_clear {
                        wgpu::LoadOp::Clear(1.0)
                    } else {
                        wgpu::LoadOp::Load
                    },
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_bind_group(0, uniform_bind_group, &[]);
        pass.set_bind_group(3, &self.bone_bind_group, &[]);
        let mut current_blend: Option<BlendKind> = None;
        for &draw_idx in indices {
            let Some(prepared) = self.draws.get(draw_idx) else {
                continue;
            };
            let Some(gpu_model) = self.models.get(prepared.model).and_then(Option::as_ref) else {
                continue;
            };
            let Some(mesh) = gpu_model.meshes.get(prepared.mesh) else {
                continue;
            };
            let Some(material) = gpu_model.materials.get(prepared.material) else {
                continue;
            };
            if current_blend != Some(prepared.blend) {
                let pipeline = match prepared.blend {
                    BlendKind::Opaque => &self.opaque_pipeline,
                    BlendKind::Translucent => &self.translucent_pipeline,
                    BlendKind::Additive => &self.additive_pipeline,
                };
                pass.set_pipeline(pipeline);
                current_blend = Some(prepared.blend);
            }
            pass.set_bind_group(1, &material.bind_group, &[]);
            let stride = u32::try_from(self.draw_stride).unwrap_or(u32::MAX);
            let offset = prepared.uniform_slot.saturating_mul(stride);
            pass.set_bind_group(2, &self.uniform_bind_group, &[offset]);
            pass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
            pass.set_index_buffer(mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..mesh.index_count, 0, 0..1);
        }
    }

    /// Encode world skinned draws (opaque then blended; depth Load/store).
    pub(crate) fn encode_world_pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        color_view: &wgpu::TextureView,
        depth_view: &wgpu::TextureView,
        uniform_bind_group: &wgpu::BindGroup,
    ) {
        let mut indices: Vec<usize> = Vec::new();
        for (i, draw) in self.draws.iter().enumerate() {
            if draw.pass == SkinnedPass::World && draw.blend == BlendKind::Opaque {
                indices.push(i);
            }
        }
        for (i, draw) in self.draws.iter().enumerate() {
            if draw.pass == SkinnedPass::World && draw.blend != BlendKind::Opaque {
                indices.push(i);
            }
        }
        self.encode_draw_list(
            encoder,
            color_view,
            depth_view,
            uniform_bind_group,
            &indices,
            false,
            "engine-render:skinned-world",
        );
    }

    /// Encode viewmodel skinned draws with a cleared depth buffer so the
    /// viewmodel never clips into world geometry.
    pub(crate) fn encode_viewmodel_pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        color_view: &wgpu::TextureView,
        depth_view: &wgpu::TextureView,
        uniform_bind_group: &wgpu::BindGroup,
    ) {
        let mut indices: Vec<usize> = Vec::new();
        for (i, draw) in self.draws.iter().enumerate() {
            if draw.pass == SkinnedPass::Viewmodel && draw.blend == BlendKind::Opaque {
                indices.push(i);
            }
        }
        for (i, draw) in self.draws.iter().enumerate() {
            if draw.pass == SkinnedPass::Viewmodel && draw.blend != BlendKind::Opaque {
                indices.push(i);
            }
        }
        self.encode_draw_list(
            encoder,
            color_view,
            depth_view,
            uniform_bind_group,
            &indices,
            true,
            "engine-render:skinned-viewmodel",
        );
    }
}

fn make_uniform_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    buffer: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("engine-render:skinned-draw-uniform-bind-group"),
        layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer,
                offset: 0,
                size: NonZeroU64::new(DRAW_UNIFORM_SIZE),
            }),
        }],
    })
}

fn make_bone_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    buffer: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("engine-render:skinned-bone-bind-group"),
        layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: buffer.as_entire_binding(),
        }],
    })
}

fn build_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    color_format: wgpu::TextureFormat,
    label: &'static str,
    blend: BlendKind,
) -> wgpu::RenderPipeline {
    const VERTEX_ATTRS: [wgpu::VertexAttribute; 5] = [
        wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x3,
            offset: 0,
            shader_location: 0,
        },
        wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x3,
            offset: 12,
            shader_location: 1,
        },
        wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x2,
            offset: 24,
            shader_location: 2,
        },
        wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Uint16x4,
            offset: 32,
            shader_location: 3,
        },
        wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x4,
            offset: 40,
            shader_location: 4,
        },
    ];
    let vertex_layout = wgpu::VertexBufferLayout {
        array_stride: size_of::<SkinnedVertex>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &VERTEX_ATTRS,
    };
    let opaque = blend == BlendKind::Opaque;
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_main"),
            compilation_options: Default::default(),
            buffers: &[Some(vertex_layout)],
        },
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some("fs_main"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: color_format,
                blend: blend_state(blend),
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_face: wgpu::FrontFace::Ccw,
            // Studio meshes are authored for gentle culling/possibly
            // $nocull materials; disable culling so arms/cloth never show
            // holes in the simplified lighting path.
            cull_mode: None,
            unclipped_depth: false,
            polygon_mode: wgpu::PolygonMode::Fill,
            conservative: false,
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: super::DEPTH_FORMAT,
            depth_write_enabled: Some(opaque),
            depth_compare: Some(if opaque {
                wgpu::CompareFunction::Less
            } else {
                wgpu::CompareFunction::LessEqual
            }),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: wgpu::MultisampleState {
            count: 1,
            mask: !0,
            alpha_to_coverage_enabled: false,
        },
        multiview_mask: None,
        cache: None,
    })
}
