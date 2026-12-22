//! GPU render test for the engine-ui 2D pass: a translucent panel and
//! bitmap text drawn over a cleared target must change the covered pixels
//! and leave uncovered pixels untouched. Skips when no GPU adapter exists.

use engine_ui::{Color, DrawList, Rect, UiRenderer, UiTexture};

const WIDTH: u32 = 320;
const HEIGHT: u32 = 180;

fn create_device() -> Option<(wgpu::Device, wgpu::Queue)> {
    let mut instance_desc = wgpu::InstanceDescriptor::new_without_display_handle();
    instance_desc.backends = wgpu::Backends::all().with_env();
    let instance = wgpu::Instance::new(instance_desc);
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::default(),
        force_fallback_adapter: false,
        compatible_surface: None,
        apply_limit_buckets: false,
    }))
    .ok()?;
    pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("engine-ui test"),
        required_features: wgpu::Features::empty(),
        required_limits: wgpu::Limits::default(),
        ..Default::default()
    }))
    .ok()
}

fn render(draw_list: &DrawList) -> Option<Vec<u8>> {
    let (device, queue) = create_device()?;
    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("engine-ui test target"),
        size: wgpu::Extent3d {
            width: WIDTH,
            height: HEIGHT,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());

    let mut ui = UiRenderer::new(&device, &queue, format);
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("engine-ui test encoder"),
    });
    // Clear the target to pure blue, then layer the UI on top.
    {
        let _clear = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("engine-ui test clear"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color {
                        r: 0.0,
                        g: 0.0,
                        b: 1.0,
                        a: 1.0,
                    }),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
    }
    ui.encode(
        &device,
        &queue,
        &mut encoder,
        &view,
        WIDTH,
        HEIGHT,
        draw_list,
    );

    let padded_row = (WIDTH * 4).div_ceil(256) * 256;
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("engine-ui test readback"),
        size: (padded_row * HEIGHT) as u64,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: &texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &readback,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded_row),
                rows_per_image: Some(HEIGHT),
            },
        },
        wgpu::Extent3d {
            width: WIDTH,
            height: HEIGHT,
            depth_or_array_layers: 1,
        },
    );
    queue.submit(std::iter::once(encoder.finish()));

    let slice = readback.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |result| {
        let _ = tx.send(result);
    });
    device.poll(wgpu::PollType::wait_indefinitely()).ok()?;
    let result = rx.recv_timeout(std::time::Duration::from_secs(10)).ok()?;
    result.ok()?;
    let data = slice.get_mapped_range().ok()?;
    let row_bytes = WIDTH as usize * 4;
    let mut out = Vec::with_capacity(row_bytes * HEIGHT as usize);
    for y in 0..HEIGHT as usize {
        let start = y * padded_row as usize;
        out.extend_from_slice(&data[start..start + row_bytes]);
    }
    drop(data);
    readback.unmap();
    Some(out)
}

fn pixel(image: &[u8], x: u32, y: u32) -> [u8; 4] {
    let idx = ((y * WIDTH + x) * 4) as usize;
    [image[idx], image[idx + 1], image[idx + 2], image[idx + 3]]
}

#[test]
fn ui_panel_and_text_draw_over_scene_target() {
    let mut list = DrawList::new();
    let panel = Rect::new(40.0, 40.0, 240.0, 100.0);
    list.rect(panel, Color::rgba8(0, 0, 0, 180));
    list.rect_outline(panel, 2.0, Color::rgba8(245, 166, 35, 255));
    list.text_shadowed(
        60.0,
        70.0,
        3,
        "SOURCE-RS UI",
        Color::rgb8(255, 255, 255),
        2.0,
        Color::rgba8(0, 0, 0, 200),
    );
    assert!(list.vertex_count() > 60);

    let Some(image) = render(&list) else {
        println!("SKIP: no GPU adapter available");
        return;
    };
    assert_eq!(image.len(), (WIDTH * HEIGHT * 4) as usize);

    // Uncovered corner still pure blue from the clear pass.
    assert_eq!(pixel(&image, 2, 2), [0, 0, 255, 255], "corner untouched");
    // Inside the translucent panel the blue is darkened but not erased.
    let inside = pixel(&image, 50, 50);
    assert!(
        inside[2] < 200 && inside[2] > 0,
        "panel blends over blue: {inside:?}"
    );
    assert!(
        inside[0] < 30 && inside[1] < 30,
        "panel is dark: {inside:?}"
    );
    // Border pixel carries the accent orange (red high, blue low).
    let border = pixel(&image, 100, 41);
    assert!(
        border[0] > 120 && border[2] < 160,
        "accent border visible: {border:?}"
    );
    // White glyph pixels exist inside the text run.
    let mut bright = 0;
    for y in 68..102 {
        for x in 58..240 {
            let p = pixel(&image, x, y);
            if p[0] > 200 && p[1] > 200 && p[2] > 200 {
                bright += 1;
            }
        }
    }
    assert!(bright > 40, "expected text glyph pixels, got {bright}");

    // An empty draw list is a no-op: pixels stay untouched.
    let empty = DrawList::new();
    let Some(image_empty) = render(&empty) else {
        panic!("second render lost the GPU adapter");
    };
    assert_eq!(pixel(&image_empty, 50, 50), [0, 0, 255, 255]);
    assert_eq!(pixel(&image_empty, 100, 41), [0, 0, 255, 255]);
}

#[test]
fn ui_texture_quad_and_clip_render_over_scene_target() {
    let mut list = DrawList::new();
    // Opaque red 2x2 texture drawn in the left half, clipped to 40x40 px.
    let texture = UiTexture::new(42, 2, 2, [255u8, 0, 0, 255].repeat(4));
    list.push_clip(Rect::new(20.0, 20.0, 40.0, 40.0));
    list.draw_texture(
        &texture,
        Rect::new(0.0, 0.0, 160.0, 160.0),
        Color::rgb8(255, 255, 255),
    );
    list.pop_clip();
    assert!(list.vertex_count() > 0);
    let Some(image) = render(&list) else {
        println!("SKIP: no GPU adapter available");
        return;
    };
    // Inside the clip the red texture replaced the blue clear colour.
    let inside = pixel(&image, 30, 30);
    assert!(
        inside[0] > 200 && inside[2] < 40,
        "texture quad inside clip: {inside:?}"
    );
    // Outside the clip rectangle stays pure blue.
    assert_eq!(
        pixel(&image, 100, 100),
        [0, 0, 255, 255],
        "clipped region untouched"
    );
    assert_eq!(
        pixel(&image, 200, 100),
        [0, 0, 255, 255],
        "outside quad untouched"
    );
}
