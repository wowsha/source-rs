//! 3D skybox pass (P21): pipelines, per-frame sky camera/fog uniform,
//! and draw helpers. Kept in its own module so `lib.rs` integration is
//! limited to cache wiring and the prepass call in `encode_scene`.
//!
//! Coordinate convention (matches SDK `CSkyboxView::DrawInternal` and
//! noclip's `sky_camera.modelMatrix`): `SkyDesc.chunks` positions are
//! already in skybox space — world positions translated by
//! `-sky_camera.origin`, still authored at 1/entity_scale (default
//! 1/16). The sky camera eye is `main_eye * SkyDesc.scale` with
//! `SkyDesc.scale = 1/entity_scale`; rotation/FOV/aspect/depth range
//! are the main camera's. That yields the exact Source view
//! `origin_sky = sky_camera.origin + eye / scale` after the geometry
//! translation cancels the origin. Fog start/end are scaled by the
//! same `SkyDesc.scale` because distances in skybox space are
//! `1/scale` of the map's authored fog distances; fog colour and max
//! density ride in the shared camera uniform (map fog state).

use bytemuck::Zeroable;
use engine_core::scene::{Camera, MeshChunk, RenderScene};
use wgpu::util::DeviceExt;

/// Per-frame 3D-sky uniform block (96 bytes, std140-compatible).
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub(crate) struct Sky3dParams {
    pub(crate) sky_view_proj: [f32; 16],
    pub(crate) sky_camera_eye: [f32; 3],
    pub(crate) fog_start: f32,
    pub(crate) fog_end: f32,
    pub(crate) _pad0: f32,
    pub(crate) _pad1: [f32; 2],
}

/// Default skybox scale (1 / 16) when a descriptor has no usable scale.
const DEFAULT_SKY_SCALE: f32 = 1.0 / 16.0;

fn finite_or(value: f32, fallback: f32) -> f32 {
    if value.is_finite() { value } else { fallback }
}

impl Sky3dParams {
    /// Build the per-frame sky uniform from the main camera and scene:
    /// sky-space camera eye = main eye * SkyDesc.scale (rotation and
    /// projection unchanged), fog distances scaled to skybox space
    /// from the map's fog state.
    pub(crate) fn for_frame(camera: &Camera, scene: &RenderScene) -> Self {
        let scale = scene
            .sky
            .as_ref()
            .map(|sky| sky.scale)
            .filter(|s| s.is_finite() && *s > 0.0)
            .unwrap_or(DEFAULT_SKY_SCALE);
        let eye = camera.eye * scale;
        let sky_camera = Camera {
            eye,
            forward: camera.forward,
            up: camera.up,
            fov_y_deg: camera.fov_y_deg,
            aspect: camera.aspect,
            znear: camera.znear,
            zfar: camera.zfar,
        };
        let effective_fog = crate::effective_fog(scene, camera.eye);
        let (fog_start, fog_end) = match effective_fog {
            Some(fog) if fog.enabled => (
                finite_or(fog.start, 0.0) * scale,
                finite_or(fog.end, 0.0) * scale,
            ),
            _ => (0.0, 0.0),
        };
        Self {
            sky_view_proj: sky_camera.view_proj().to_cols_array(),
            sky_camera_eye: [
                finite_or(eye.x, 0.0),
                finite_or(eye.y, 0.0),
                finite_or(eye.z, 0.0),
            ],
            fog_start,
            fog_end,
            _pad0: 0.0,
            _pad1: [0.0, 0.0],
        }
    }
}

/// 3D-sky pipelines + the bind group layout for [`Sky3dParams`].
pub(crate) struct Sky3dPipelines {
    pub(crate) params_layout: wgpu::BindGroupLayout,
    textured_pipeline: wgpu::RenderPipeline,
    flat_pipeline: wgpu::RenderPipeline,
    textured_translucent_pipeline: wgpu::RenderPipeline,
    flat_translucent_pipeline: wgpu::RenderPipeline,
}

/// Build the 3D-sky shader module and its four opaque/translucent
/// flat/textured pipelines. Shares the world `Vertex` layout and the
/// world texture bind group layout (group 1); group 0 is the shared
/// camera uniform and group 2 is [`Sky3dParams`].
pub(crate) fn build_pipelines(
    device: &wgpu::Device,
    color_format: wgpu::TextureFormat,
    camera_layout: &wgpu::BindGroupLayout,
    texture_layout: &wgpu::BindGroupLayout,
) -> Sky3dPipelines {
    let params_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("engine-render:sky3d-params-layout"),
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: std::num::NonZeroU64::new(
                    std::mem::size_of::<Sky3dParams>() as u64
                ),
            },
            count: None,
        }],
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("engine-render:sky3d-pipeline-layout"),
        bind_group_layouts: &[
            Some(camera_layout),
            Some(texture_layout),
            Some(&params_layout),
        ],
        immediate_size: 0,
    });
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("engine-render:sky3d"),
        source: wgpu::ShaderSource::Wgsl(include_str!("sky3d.wgsl").into()),
    });
    let textured_pipeline = crate::make_pipeline(
        device,
        "engine-render:sky3d-textured-pipeline",
        &layout,
        &shader,
        color_format,
        "fs_textured",
        None,
        true,
        wgpu::CompareFunction::Less,
    );
    let flat_pipeline = crate::make_pipeline(
        device,
        "engine-render:sky3d-flat-pipeline",
        &layout,
        &shader,
        color_format,
        "fs_flat",
        None,
        true,
        wgpu::CompareFunction::Less,
    );
    let textured_translucent_pipeline = crate::make_pipeline(
        device,
        "engine-render:sky3d-textured-translucent-pipeline",
        &layout,
        &shader,
        color_format,
        "fs_textured",
        Some(crate::ALPHA_BLEND),
        false,
        wgpu::CompareFunction::LessEqual,
    );
    let flat_translucent_pipeline = crate::make_pipeline(
        device,
        "engine-render:sky3d-flat-translucent-pipeline",
        &layout,
        &shader,
        color_format,
        "fs_flat_translucent",
        Some(crate::ALPHA_BLEND),
        false,
        wgpu::CompareFunction::LessEqual,
    );
    Sky3dPipelines {
        params_layout,
        textured_pipeline,
        flat_pipeline,
        textured_translucent_pipeline,
        flat_translucent_pipeline,
    }
}

/// Per-renderer 3D-sky uniform buffer + bind group, refreshed every
/// frame with `queue.write_buffer` (never rebuilds geometry/cache).
pub(crate) struct Sky3dUniformCache {
    #[allow(dead_code)]
    buffer: wgpu::Buffer,
    pub(crate) bind_group: wgpu::BindGroup,
}

impl Sky3dUniformCache {
    pub(crate) fn new(device: &wgpu::Device, layout: &wgpu::BindGroupLayout) -> Self {
        let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("engine-render:sky3d-params"),
            contents: bytemuck::bytes_of(&Sky3dParams::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("engine-render:sky3d-params"),
            layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: buffer.as_entire_binding(),
            }],
        });
        Self { buffer, bind_group }
    }

    pub(crate) fn update(&self, queue: &wgpu::Queue, params: Sky3dParams) {
        queue.write_buffer(&self.buffer, 0, bytemuck::bytes_of(&params));
    }
}

/// Draw the opaque 3D-sky chunks (depth-writing, `Less`) of a scene
/// into the sky prepass. No-op when the scene has no sky chunks or
/// none of them produced GPU geometry.
pub(crate) fn draw_opaque(
    pass: &mut wgpu::RenderPass<'_>,
    scene: &RenderScene,
    uniforms: &crate::UniformCache,
    pipelines: &crate::BuiltPipelines,
    cache: &crate::SceneCache,
) {
    let Some(sky) = scene.sky.as_ref() else {
        return;
    };
    let Some(dummy_bind_group) = cache.dummy_texture_bind_group.as_ref() else {
        return;
    };
    for (chunk, buffers) in sky.chunks.iter().zip(cache.sky_geometry.iter()) {
        if chunk.translucent {
            continue;
        }
        let Some(buffers) = buffers.as_ref() else {
            continue;
        };
        draw_sky_chunk(
            pass,
            chunk,
            buffers,
            dummy_bind_group,
            uniforms,
            pipelines,
            cache,
            false,
        );
    }
}

/// Draw the translucent 3D-sky chunks (alpha blend, no depth write,
/// back-to-front by centroid distance to the sky camera eye).
pub(crate) fn draw_translucent(
    pass: &mut wgpu::RenderPass<'_>,
    scene: &RenderScene,
    camera: &Camera,
    uniforms: &crate::UniformCache,
    pipelines: &crate::BuiltPipelines,
    cache: &crate::SceneCache,
) {
    let Some(sky) = scene.sky.as_ref() else {
        return;
    };
    if !sky.chunks.iter().any(|chunk| chunk.translucent) {
        return;
    }
    let Some(dummy_bind_group) = cache.dummy_texture_bind_group.as_ref() else {
        return;
    };
    let scale = if sky.scale.is_finite() && sky.scale > 0.0 {
        sky.scale
    } else {
        DEFAULT_SKY_SCALE
    };
    let eye = camera.eye * scale;
    let mut order: Vec<(usize, f32)> = Vec::new();
    for (index, (chunk, buffers)) in sky.chunks.iter().zip(cache.sky_geometry.iter()).enumerate() {
        if !chunk.translucent || buffers.is_none() {
            continue;
        }
        let mut sum = glam::Vec3::ZERO;
        for p in &chunk.positions {
            sum += glam::Vec3::new(p[0], p[1], p[2]);
        }
        let centroid = if chunk.positions.is_empty() {
            glam::Vec3::ZERO
        } else {
            sum / chunk.positions.len() as f32
        };
        order.push((index, (centroid - eye).length_squared()));
    }
    order.sort_by(|a, b| b.1.total_cmp(&a.1));
    for (index, _) in order {
        let chunk = &sky.chunks[index];
        let Some(buffers) = cache.sky_geometry[index].as_ref() else {
            continue;
        };
        draw_sky_chunk(
            pass,
            chunk,
            buffers,
            dummy_bind_group,
            uniforms,
            pipelines,
            cache,
            true,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_sky_chunk(
    pass: &mut wgpu::RenderPass<'_>,
    chunk: &MeshChunk,
    buffers: &crate::ChunkBuffers,
    dummy_bind_group: &wgpu::BindGroup,
    uniforms: &crate::UniformCache,
    pipelines: &crate::BuiltPipelines,
    cache: &crate::SceneCache,
    translucent: bool,
) {
    let key = crate::texture_key_for_chunk(
        chunk,
        &cache.textures,
        &cache.lightmap_pages,
        &cache.cubemaps,
        &cache.texture_bind_groups,
    );
    let (pipeline, bind_group) = match key {
        Some(key) => {
            let pipeline = if translucent {
                &pipelines.sky3d.textured_translucent_pipeline
            } else {
                &pipelines.sky3d.textured_pipeline
            };
            let Some(bind_group) = cache.texture_bind_groups.get(&key) else {
                return;
            };
            (pipeline, bind_group)
        }
        None => {
            let pipeline = if translucent {
                &pipelines.sky3d.flat_translucent_pipeline
            } else {
                &pipelines.sky3d.flat_pipeline
            };
            (pipeline, dummy_bind_group)
        }
    };
    pass.set_bind_group(0, &uniforms.bind_group, &[]);
    pass.set_bind_group(1, bind_group, &[]);
    pass.set_bind_group(2, &cache.sky3d_uniforms.bind_group, &[]);
    pass.set_pipeline(pipeline);
    pass.set_vertex_buffer(0, buffers.vertex.slice(..));
    pass.set_index_buffer(buffers.index.slice(..), wgpu::IndexFormat::Uint32);
    pass.draw_indexed(0..buffers.index_count, 0, 0..1);
}
