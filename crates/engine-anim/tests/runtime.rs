//! engine-anim runtime tests: synthetic studio trio (RLE decode, hierarchy,
//! bind pose, attachments, blend grid, weight mask, events, crossfade,
//! looping) plus HL2_DIR-gated real weapon/NPC model tests.

use std::sync::Arc;

use engine_anim::{
    AnimInstance, BoneTransform, StudioModel, load_standalone, normalize_asset_path,
};
use glam::{Mat4, Quat, Vec3};

// ===========================================================================
// Synthetic studio trio builder (original test fixture; no game content)
// ===========================================================================

const CHECKSUM: u32 = 0x1122_3344;
const HEADER_LEN: usize = 0x198;
const BONE_STRIDE: usize = 0xD8;
const ANIMDESC_STRIDE: usize = 0x64;
const SEQDESC_STRIDE: usize = 0xD4;
const EVENT_STRIDE: usize = 0x50;
const ATTACHMENT_STRIDE: usize = 0x5C;
const POSEPARAM_STRIDE: usize = 0x14;
const TEXTURE_STRIDE: usize = 0x40;
const BODYPART_STRIDE: usize = 0x10;
const MODEL_STRIDE: usize = 0x94;
const MESH_STRIDE: usize = 0x74;
const VVD_HEADER: usize = 0x40;
const VVD_VERTEX: usize = 48;
const VTX_HEADER: usize = 0x24;

fn w_u16(buf: &mut Vec<u8>, off: usize, v: u16) {
    if buf.len() < off + 2 {
        buf.resize(off + 2, 0);
    }
    buf[off..off + 2].copy_from_slice(&v.to_le_bytes());
}
fn w_i16(buf: &mut Vec<u8>, off: usize, v: i16) {
    w_u16(buf, off, v as u16);
}
fn w_i32(buf: &mut Vec<u8>, off: usize, v: i32) {
    if buf.len() < off + 4 {
        buf.resize(off + 4, 0);
    }
    buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
}
fn w_u32(buf: &mut Vec<u8>, off: usize, v: u32) {
    w_i32(buf, off, v as i32);
}
fn w_f32(buf: &mut Vec<u8>, off: usize, v: f32) {
    w_u32(buf, off, v.to_bits());
}
fn append_str(buf: &mut Vec<u8>, s: &str) -> usize {
    let off = buf.len();
    buf.extend_from_slice(s.as_bytes());
    buf.push(0);
    off
}
fn align4(v: usize) -> usize {
    (v + 3) & !3
}
fn grow(buf: &mut Vec<u8>, len: usize) -> usize {
    let off = align4(buf.len());
    buf.resize(off + len, 0);
    off
}

/// Encode a list of i16 values as one RLE block (valid = values.len(),
/// total = frames; trailing frames repeat the last value).
fn rle_block(values: &[i16], frames: u8) -> Vec<u8> {
    assert!(!values.is_empty() && values.len() <= usize::from(frames));
    let mut out = Vec::with_capacity(2 + values.len() * 2);
    out.push(values.len() as u8);
    out.push(frames);
    for v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// Append one `mstudioanim_t` (rotation + position streams) to `blob` and
/// return its offset. Layout matches the shipped engine data: rotation
/// data at `+4`, position data directly after it, then the RLE streams
/// addressed by the value-pointer offsets.
fn push_track(
    blob: &mut Vec<u8>,
    bone: u8,
    flags: u8,
    rot_axes: &[Option<Vec<u8>>; 3],
    _rot_total_frames: u8,
    pos_axes: &[Option<Vec<u8>>; 3],
) -> usize {
    let start = blob.len();
    blob.extend_from_slice(&[bone, flags, 0, 0]);
    let rot_ptr = if flags & 0x08 != 0 {
        let p = blob.len();
        blob.extend_from_slice(&[0u8; 6]);
        Some(p)
    } else {
        None
    };
    if flags & 0x02 != 0 {
        // RAWROT Quaternion48 identity.
        blob.extend_from_slice(&0x8000u16.to_le_bytes());
        blob.extend_from_slice(&0x8000u16.to_le_bytes());
        blob.extend_from_slice(&0x4000u16.to_le_bytes());
    }
    let pos_ptr = if flags & 0x04 != 0 {
        let p = blob.len();
        blob.extend_from_slice(&[0u8; 6]);
        Some(p)
    } else {
        None
    };
    if flags & 0x01 != 0 {
        // RAWPOS Vector48 (0.25, 2.0, 0.0).
        blob.extend_from_slice(&0x3400u16.to_le_bytes()); // 0.25
        blob.extend_from_slice(&0x4000u16.to_le_bytes()); // 2.0
        blob.extend_from_slice(&0x0000u16.to_le_bytes()); // 0.0
    }
    let mut write_axes = |ptr: usize, axes: &[Option<Vec<u8>>; 3]| {
        for axis in 0..3 {
            if let Some(stream) = &axes[axis] {
                let stream_pos = blob.len();
                blob.extend_from_slice(stream);
                let rel = stream_pos - ptr;
                assert!(rel < 32767);
                blob[ptr + axis * 2..ptr + axis * 2 + 2]
                    .copy_from_slice(&(rel as i16).to_le_bytes());
            }
        }
    };
    if let Some(ptr) = rot_ptr {
        write_axes(ptr, rot_axes);
    }
    if let Some(ptr) = pos_ptr {
        write_axes(ptr, pos_axes);
    }
    start
}

fn build_synthetic() -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    // ---- fixed-size records ----
    let mut mdl = vec![0u8; HEADER_LEN];
    let bones_off = grow(&mut mdl, BONE_STRIDE * 2);
    let anims_off = grow(&mut mdl, ANIMDESC_STRIDE * 2);
    let seqs_off = grow(&mut mdl, SEQDESC_STRIDE * 4);
    let grids_off = grow(&mut mdl, 8 * 4); // 4 sequences, up to 2 shorts each
    let events_off = grow(&mut mdl, EVENT_STRIDE * 2);
    let att_off = grow(&mut mdl, ATTACHMENT_STRIDE);
    let pose_off = grow(&mut mdl, POSEPARAM_STRIDE);
    let weight_off = grow(&mut mdl, 8);
    let tex_off = grow(&mut mdl, TEXTURE_STRIDE);
    let cd_off = grow(&mut mdl, 4);
    let skin_off = grow(&mut mdl, 2);
    let bp_off = grow(&mut mdl, BODYPART_STRIDE);
    let model_off = grow(&mut mdl, MODEL_STRIDE);
    let mesh_off = grow(&mut mdl, MESH_STRIDE);

    // Strings.
    let bone0_name = append_str(&mut mdl, "root");
    let bone1_name = append_str(&mut mdl, "child");
    let anim0_name = append_str(&mut mdl, "wave");
    let anim1_name = append_str(&mut mdl, "hold");
    let seq_names = [
        append_str(&mut mdl, "wave01"),
        append_str(&mut mdl, "hold01"),
        append_str(&mut mdl, "blend01"),
        append_str(&mut mdl, "masked01"),
    ];
    let act_names = [
        append_str(&mut mdl, "ACT_WAVE"),
        append_str(&mut mdl, "ACT_HOLD"),
        append_str(&mut mdl, "ACT_BLEND"),
        append_str(&mut mdl, "ACT_MASK"),
    ];
    let ev0_name = append_str(&mut mdl, "AE_ZERO");
    let ev1_name = append_str(&mut mdl, "AE_HALF");
    let att_name = append_str(&mut mdl, "muzzle");
    let pose_name = append_str(&mut mdl, "blend_param");
    let tex_name = append_str(&mut mdl, "tex_a");
    let cd_name = append_str(&mut mdl, "models\\test\\");
    let bp_name = append_str(&mut mdl, "body");

    // ---- header ----
    mdl[0..4].copy_from_slice(b"IDST");
    w_i32(&mut mdl, 0x04, 48);
    w_u32(&mut mdl, 0x08, CHECKSUM);
    mdl[0x0C..0x0C + 14].copy_from_slice(b"synthetic.mdl\0");
    w_i32(&mut mdl, 0x9C, 2);
    w_i32(&mut mdl, 0xA0, bones_off as i32);
    w_i32(&mut mdl, 0xA4, 0);
    w_i32(&mut mdl, 0xA8, -1);
    w_i32(&mut mdl, 0xAC, 0);
    w_i32(&mut mdl, 0xB0, -1);
    w_i32(&mut mdl, 0xB4, 2);
    w_i32(&mut mdl, 0xB8, anims_off as i32);
    w_i32(&mut mdl, 0xBC, 4);
    w_i32(&mut mdl, 0xC0, seqs_off as i32);
    w_i32(&mut mdl, 0xCC, 1);
    w_i32(&mut mdl, 0xD0, tex_off as i32);
    w_i32(&mut mdl, 0xD4, 1);
    w_i32(&mut mdl, 0xD8, cd_off as i32);
    w_i32(&mut mdl, 0xDC, 1);
    w_i32(&mut mdl, 0xE0, 1);
    w_i32(&mut mdl, 0xE4, skin_off as i32);
    w_i32(&mut mdl, 0xE8, 1);
    w_i32(&mut mdl, 0xEC, bp_off as i32);
    w_i32(&mut mdl, 0xF0, 1);
    w_i32(&mut mdl, 0xF4, att_off as i32);
    for off in [0xF8usize, 0x104, 0x10C, 0x114, 0x11C] {
        w_i32(&mut mdl, off, 0);
    }
    for off in [0x108usize, 0x110, 0x118, 0x120] {
        w_i32(&mut mdl, off, -1);
    }
    w_i32(&mut mdl, 0x12C, 1);
    w_i32(&mut mdl, 0x130, pose_off as i32);
    w_i32(&mut mdl, 0x134, 0);
    w_i32(&mut mdl, 0x138, 0);
    w_i32(&mut mdl, 0x13C, 0);
    w_i32(&mut mdl, 0x148, 0x42A0_0000); // 80.0
    w_i32(&mut mdl, 0x14C, 0);
    w_i32(&mut mdl, 0x150, 0);
    w_i32(&mut mdl, 0x154, -1);
    w_i32(&mut mdl, 0x15C, 0);
    w_i32(&mut mdl, 0x160, 0);
    w_i32(&mut mdl, 0x164, -1);

    // ---- bones ----
    // root: parent -1, bind pos (1,0,0), identity quat/rot, scales (0.5, 0.5, 0.5)
    let write_bone = |mdl: &mut Vec<u8>,
                      rec: usize,
                      name_off: usize,
                      parent: i32,
                      pos: [f32; 3],
                      p2b: [f32; 12]| {
        w_i32(mdl, rec, (name_off - rec) as i32);
        w_i32(mdl, rec + 4, parent);
        for k in 0..6 {
            w_i32(mdl, rec + 8 + k * 4, -1);
        }
        for (k, v) in pos.iter().enumerate() {
            w_f32(mdl, rec + 0x20 + k * 4, *v);
        }
        // quat [0,0,0,1], rot [0,0,0]
        w_f32(mdl, rec + 0x38, 1.0);
        for k in 0..3 {
            w_f32(mdl, rec + 0x48 + k * 4, 0.5); // pos scale
        }
        for k in 0..3 {
            w_f32(mdl, rec + 0x54 + k * 4, 0.5); // rot scale
        }
        for (k, v) in p2b.iter().enumerate() {
            w_f32(mdl, rec + 0x60 + k * 4, *v);
        }
        w_f32(mdl, rec + 0x90, 0.0);
        w_f32(mdl, rec + 0x94, 0.0);
        w_f32(mdl, rec + 0x98, 0.0);
        w_f32(mdl, rec + 0x9C, 1.0);
    };
    write_bone(
        &mut mdl,
        bones_off,
        bone0_name,
        -1,
        [1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
    );
    write_bone(
        &mut mdl,
        bones_off + BONE_STRIDE,
        bone1_name,
        0,
        [0.0, 2.0, 0.0],
        [1.0, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0, -2.0, 0.0, 0.0, 1.0, 0.0],
    );

    // ---- anim descs (offsets patched after blob append) ----
    let write_animdesc = |mdl: &mut Vec<u8>, rec: usize, name_off: usize, num_frames: i32| {
        w_i32(mdl, rec + 4, (name_off - rec) as i32);
        w_f32(mdl, rec + 8, 10.0);
        w_i32(mdl, rec + 0x0C, 0);
        w_i32(mdl, rec + 0x10, num_frames);
        w_i32(mdl, rec + 0x34, 0); // anim block 0 (inline)
        w_i32(mdl, rec + 0x54, 0); // no sections
    };
    write_animdesc(&mut mdl, anims_off, anim0_name, 3);
    write_animdesc(&mut mdl, anims_off + ANIMDESC_STRIDE, anim1_name, 5);

    // ---- sequences ----
    w_i32(&mut mdl, weight_off, 1.0f32.to_bits() as i32);
    w_i32(&mut mdl, weight_off + 4, 0.0f32.to_bits() as i32);
    let mut write_seq =
        |index: usize, anims: &[i16], grid_x: i32, param_index: [i32; 2], _mask_index: i32| {
            let rec = seqs_off + index * SEQDESC_STRIDE;
            w_i32(&mut mdl, rec + 4, (seq_names[index] - rec) as i32);
            w_i32(&mut mdl, rec + 8, (act_names[index] - rec) as i32);
            w_i32(&mut mdl, rec + 0x0C, 1); // looping
            w_i32(&mut mdl, rec + 0x10, 0);
            w_i32(&mut mdl, rec + 0x14, 1);
            if index == 0 {
                w_i32(&mut mdl, rec + 0x18, 2); // events
                w_i32(&mut mdl, rec + 0x1C, (events_off as i32) - rec as i32);
            }
            w_f32(&mut mdl, rec + 0x20, -1.0);
            w_f32(&mut mdl, rec + 0x24, -2.0);
            w_f32(&mut mdl, rec + 0x28, -3.0);
            w_f32(&mut mdl, rec + 0x2C, 6.0);
            w_f32(&mut mdl, rec + 0x30, 5.0);
            w_f32(&mut mdl, rec + 0x34, 4.0);
            w_i32(&mut mdl, rec + 0x38, 1); // numblends
            w_i32(
                &mut mdl,
                rec + 0x3C,
                (grids_off as i32 + index as i32 * 8) - rec as i32,
            );
            w_i32(&mut mdl, rec + 0x40, 0); // no movement table
            w_i32(&mut mdl, rec + 0x44, grid_x);
            w_i32(&mut mdl, rec + 0x48, 1);
            w_i32(&mut mdl, rec + 0x4C, param_index[0]);
            w_i32(&mut mdl, rec + 0x50, param_index[1]);
            w_f32(&mut mdl, rec + 0x54, 0.0);
            w_f32(&mut mdl, rec + 0x58, 0.0);
            w_f32(&mut mdl, rec + 0x5C, 1.0);
            w_f32(&mut mdl, rec + 0x60, 1.0);
            w_f32(&mut mdl, rec + 0x68, 0.2);
            w_f32(&mut mdl, rec + 0x6C, 0.15);
            w_i32(&mut mdl, rec + 0x9C, _mask_index);
            for (k, anim) in anims.iter().enumerate() {
                w_i16(&mut mdl, grids_off + index * 8 + k * 2, *anim);
            }
        };
    write_seq(0, &[0], 1, [-1, -1], 0);
    write_seq(1, &[1], 1, [-1, -1], 0);
    write_seq(2, &[0, 1], 2, [0, -1], 0);
    // Fourth sequence written with explicit weight list pointer.
    write_seq(3, &[0], 1, [-1, -1], 0);
    {
        let rec = seqs_off + 3 * SEQDESC_STRIDE;
        w_i32(&mut mdl, rec + 0x9C, (weight_off as i32) - rec as i32);
    }

    // ---- events ----
    // ev0: cycle 0.33, event 10, type 0, options "zero", name AE_ZERO
    // ev1: cycle 0.5, event 11, type 1, options "half", name AE_HALF
    for (i, (cycle, id, ty, opt, name_off)) in [
        (0.33f32, 10, 16, "zero", ev0_name),
        (0.5f32, 11, 17, "half", ev1_name),
    ]
    .into_iter()
    .enumerate()
    {
        let rec = events_off + i * EVENT_STRIDE;
        w_f32(&mut mdl, rec, cycle);
        w_i32(&mut mdl, rec + 4, id);
        w_i32(&mut mdl, rec + 8, ty);
        mdl[rec + 0x0C..rec + 0x0C + opt.len()].copy_from_slice(opt.as_bytes());
        w_i32(&mut mdl, rec + 0x4C, (name_off as i32) - rec as i32);
    }

    // ---- attachment ----
    w_i32(&mut mdl, att_off, (att_name as i32) - att_off as i32);
    w_u32(&mut mdl, att_off + 4, 0);
    w_i32(&mut mdl, att_off + 8, 1);
    let local_t = [
        1.0f32, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 5.0,
    ];
    for (k, v) in local_t.iter().enumerate() {
        w_f32(&mut mdl, att_off + 0x0C + k * 4, *v);
    }

    // ---- pose parameter ----
    w_i32(&mut mdl, pose_off, (pose_name as i32) - pose_off as i32);
    w_i32(&mut mdl, pose_off + 4, 1);
    w_f32(&mut mdl, pose_off + 8, 0.0);
    w_f32(&mut mdl, pose_off + 12, 1.0);
    w_f32(&mut mdl, pose_off + 16, 0.0);

    // ---- textures / cd / skin ----
    w_i32(&mut mdl, tex_off, (tex_name as i32) - tex_off as i32);
    w_i32(&mut mdl, cd_off, cd_name as i32);
    w_u16(&mut mdl, skin_off, 0);

    // ---- body part -> model -> mesh ----
    w_i32(&mut mdl, bp_off, (bp_name as i32) - bp_off as i32);
    w_i32(&mut mdl, bp_off + 4, 1);
    w_i32(&mut mdl, bp_off + 8, 1);
    w_i32(&mut mdl, bp_off + 0x0C, (model_off as i32) - bp_off as i32);
    mdl[model_off..model_off + 4].copy_from_slice(b"tri\0");
    w_i32(&mut mdl, model_off + 0x48, 1);
    w_i32(
        &mut mdl,
        model_off + 0x4C,
        (mesh_off as i32) - model_off as i32,
    );
    w_i32(&mut mdl, model_off + 0x50, 3);
    w_i32(&mut mdl, model_off + 0x54, 0);
    w_i32(&mut mdl, model_off + 0x58, 0);
    w_i32(&mut mdl, mesh_off, 0); // skinref
    w_i32(&mut mdl, mesh_off + 8, 3);
    w_i32(&mut mdl, mesh_off + 0x0C, 0);
    w_i32(&mut mdl, mesh_off + 0x34, 3);

    // ---- animation data blob appended at end ----
    let blob_offset_in_mdl = align4(mdl.len());
    mdl.resize(blob_offset_in_mdl, 0);
    let mut blob: Vec<u8> = Vec::new();

    // anim 0 "wave": 3 frames.
    let root_x_stream = rle_block(&[0, 4, 8], 3);
    let root_yaw_stream = rle_block(&[0, 1, 2], 3);
    let t0 = push_track(
        &mut blob,
        0,
        0x0C, // ANIMROT | ANIMPOS
        &[None, None, Some(root_yaw_stream)],
        3,
        &[Some(root_x_stream), None, None],
    );
    // child: RAWPOS | RAWROT
    let t1 = push_track(
        &mut blob,
        1,
        0x03,
        &[None, None, None],
        3,
        &[None, None, None],
    );
    let next = (t1 - t0) as i16;
    w_i16(&mut blob, t0 + 2, next);
    // t1 nextoffset stays 0.

    // anim 1 "hold": 5 frames; root X uses two RLE blocks (frames 0,1 then
    // 2..4 repeat), yaw constant.
    let mut hold_x = rle_block(&[0, 8], 2);
    hold_x.extend_from_slice(&rle_block(&[16], 3));
    let hold_yaw = rle_block(&[1], 5);
    let t2 = push_track(
        &mut blob,
        0,
        0x0C,
        &[None, None, Some(hold_yaw)],
        5,
        &[Some(hold_x), None, None],
    );
    let t3 = push_track(
        &mut blob,
        1,
        0x03,
        &[None, None, None],
        5,
        &[None, None, None],
    );
    let next = (t3 - t2) as i16;
    w_i16(&mut blob, t2 + 2, next);

    mdl.extend_from_slice(&blob);
    // Patch anim indices (relative to their animdesc record).
    w_i32(
        &mut mdl,
        anims_off + 0x38,
        (blob_offset_in_mdl + t0) as i32 - anims_off as i32,
    );
    w_i32(
        &mut mdl,
        anims_off + ANIMDESC_STRIDE + 0x38,
        (blob_offset_in_mdl + t2) as i32 - (anims_off + ANIMDESC_STRIDE) as i32,
    );

    // ---- VVD ----
    let mut vvd = vec![0u8; VVD_HEADER + 3 * VVD_VERTEX + 3 * 16];
    vvd[0..4].copy_from_slice(b"IDSV");
    w_i32(&mut vvd, 0x04, 4);
    w_u32(&mut vvd, 0x08, CHECKSUM);
    w_i32(&mut vvd, 0x0C, 1);
    w_i32(&mut vvd, 0x10, 3);
    w_i32(&mut vvd, 0x30, 0);
    w_i32(&mut vvd, 0x34, VVD_HEADER as i32);
    w_i32(&mut vvd, 0x38, VVD_HEADER as i32);
    w_i32(&mut vvd, 0x3C, (VVD_HEADER + 3 * VVD_VERTEX) as i32);
    let positions = [[0.0f32, 0.0, 0.0], [4.0, 0.0, 0.0], [0.0, 4.0, 0.0]];
    for (i, p) in positions.iter().enumerate() {
        let base = VVD_HEADER + i * VVD_VERTEX;
        w_f32(&mut vvd, base, 1.0);
        vvd[base + 12] = 1; // bone 1 (child)
        vvd[base + 15] = 1; // numBones
        for (k, v) in p.iter().enumerate() {
            w_f32(&mut vvd, base + 16 + k * 4, *v);
        }
        w_f32(&mut vvd, base + 36, 1.0); // normal z
        w_f32(&mut vvd, base + 40, 0.5); // uv
    }

    // ---- VTX ----
    let sg_stride = 0x19usize;
    let strip_stride = 85usize; // 27-byte strip + 8-byte bone change? keep records separate below
    let _ = strip_stride;
    let mut vtx = vec![0u8; VTX_HEADER];
    let vbp = grow(&mut vtx, 8);
    let vmodel = grow(&mut vtx, 8);
    let vlod = grow(&mut vtx, 12);
    let vmesh = grow(&mut vtx, 9);
    let vsg = grow(&mut vtx, sg_stride);
    let vverts = grow(&mut vtx, 9 * 3);
    let vidx = grow(&mut vtx, 2 * 3);
    let vstrip = grow(&mut vtx, 0x1B);
    let vchanges = grow(&mut vtx, 8);
    let vrepl = grow(&mut vtx, 8);
    vtx[0..4].copy_from_slice(&7i32.to_le_bytes());
    w_i32(&mut vtx, 0x04, 24);
    w_u16(&mut vtx, 0x08, 53);
    w_u16(&mut vtx, 0x0A, 9);
    w_i32(&mut vtx, 0x0C, 3);
    w_u32(&mut vtx, 0x10, CHECKSUM);
    w_i32(&mut vtx, 0x14, 1);
    w_i32(&mut vtx, 0x18, vrepl as i32);
    w_i32(&mut vtx, 0x1C, 1);
    w_i32(&mut vtx, 0x20, vbp as i32);
    w_i32(&mut vtx, vbp, 1);
    w_i32(&mut vtx, vbp + 4, (vmodel as i32) - vbp as i32);
    w_i32(&mut vtx, vmodel, 1);
    w_i32(&mut vtx, vmodel + 4, (vlod as i32) - vmodel as i32);
    w_i32(&mut vtx, vlod, 1);
    w_i32(&mut vtx, vlod + 4, (vmesh as i32) - vlod as i32);
    w_i32(&mut vtx, vmesh, 1);
    w_i32(&mut vtx, vmesh + 4, (vsg as i32) - vmesh as i32);
    w_i32(&mut vtx, vsg, 3);
    w_i32(&mut vtx, vsg + 4, (vverts as i32) - vsg as i32);
    w_i32(&mut vtx, vsg + 8, 3);
    w_i32(&mut vtx, vsg + 12, (vidx as i32) - vsg as i32);
    w_i32(&mut vtx, vsg + 16, 1);
    w_i32(&mut vtx, vsg + 20, (vstrip as i32) - vsg as i32);
    vtx[vsg + 24] = 0x02; // HWSKINNED
    for i in 0..3 {
        let rec = vverts + i * 9;
        vtx[rec] = 0; // boneWeightIndex[0] = 0
        vtx[rec + 3] = 1; // numBones
        w_u16(&mut vtx, rec + 4, i as u16);
        vtx[rec + 6] = 0; // hardware slot 0 -> mapped to bone 1 by change table
    }
    for i in 0..3 {
        w_u16(&mut vtx, vidx + i * 2, i as u16);
    }
    w_i32(&mut vtx, vstrip, 3);
    w_i32(&mut vtx, vstrip + 4, 0);
    w_i32(&mut vtx, vstrip + 8, 3);
    w_i32(&mut vtx, vstrip + 12, 0);
    w_u16(&mut vtx, vstrip + 16, 1);
    vtx[vstrip + 18] = 1; // IS_TRILIST
    w_i32(&mut vtx, vstrip + 19, 1);
    w_i32(&mut vtx, vstrip + 23, (vchanges as i32) - vstrip as i32);
    w_i32(&mut vtx, vchanges, 0); // hardwareID
    w_i32(&mut vtx, vchanges + 4, 1); // global bone 1 (child)
    // material replacement list: numReplacements 0, offset 8
    w_i32(&mut vtx, vrepl, 0);
    w_i32(&mut vtx, vrepl + 4, 8);

    (mdl, vvd, vtx)
}

fn synthetic_model() -> Arc<StudioModel> {
    let (mdl, vvd, vtx) = build_synthetic();
    let model = load_standalone(&mdl, &vvd, &vtx).expect("synthetic studio trio loads");
    Arc::new(model)
}

fn assert_mat_close(a: Mat4, b: Mat4, tol: f32, what: &str) {
    for (ca, cb) in a.to_cols_array().iter().zip(b.to_cols_array().iter()) {
        assert!(
            (ca - cb).abs() <= tol,
            "{what}: {a:?} != {b:?} (max component delta > {tol})"
        );
    }
}

fn assert_finite_mats(mats: &[Mat4], what: &str) {
    assert!(!mats.is_empty(), "{what}: no matrices");
    for m in mats {
        for v in m.to_cols_array() {
            assert!(v.is_finite(), "{what}: non-finite matrix {m:?}");
        }
    }
}

fn assert_finite_pose(pose: &[BoneTransform], what: &str) {
    assert!(!pose.is_empty(), "{what}: empty pose");
    for t in pose {
        assert!(t.pos.is_finite(), "{what}: non-finite pos");
        assert!(
            t.rot.to_array().iter().all(|v| v.is_finite()),
            "{what}: non-finite rot"
        );
    }
}

// ===========================================================================
// Synthetic CPU tests
// ===========================================================================

#[test]
fn synthetic_model_parses_and_stats_are_clean() {
    let model = synthetic_model();
    assert_eq!(model.name, "synthetic.mdl");
    assert_eq!(model.bones().len(), 2);
    assert_eq!(model.sequences().len(), 4);
    assert_eq!(model.animations.len(), 2);
    assert_eq!(model.meshes.len(), 1);
    assert_eq!(model.materials, vec!["models/test/tex_a".to_string()]);
    assert_eq!(model.mesh_material(0, 0), Some("models/test/tex_a"));
    assert_eq!(model.stats.bad_tracks, 0);
    assert_eq!(model.stats.clips_without_data, 0);
    assert_eq!(model.stats.missing_includes, 0);
    assert_eq!(model.stats.missing_anim_blocks, 0);
    assert_eq!(model.attachments().len(), 1);
    assert_eq!(model.attachments()[0].name, "muzzle");
    assert_eq!(model.meshes[0].positions.len(), 3);
    assert_eq!(model.meshes[0].indices, vec![0, 1, 2]);
    assert_eq!(model.meshes[0].bone_indices[0], [1, 0, 0, 0]);
    assert_eq!(model.meshes[0].bone_weights[0], [1.0, 0.0, 0.0, 0.0]);
}

#[test]
fn bind_pose_skinning_is_identity() {
    let model = synthetic_model();
    let bind = model.bind_pose();
    assert_eq!(bind.len(), 2);
    assert!((bind[0].pos - Vec3::new(1.0, 0.0, 0.0)).length() < 1e-6);
    assert!((bind[1].pos - Vec3::new(0.0, 2.0, 0.0)).length() < 1e-6);
    let mut world = Vec::new();
    model.compute_world_bones(&bind, &mut world);
    assert_mat_close(
        world[0],
        Mat4::from_translation(Vec3::new(1.0, 0.0, 0.0)),
        1e-5,
        "bind root world",
    );
    assert_mat_close(
        world[1],
        Mat4::from_translation(Vec3::new(1.0, 2.0, 0.0)),
        1e-5,
        "bind child world",
    );
    let mut skin = Vec::new();
    model.compute_skinning_matrices(&world, &mut skin);
    assert_mat_close(skin[0], Mat4::IDENTITY, 1e-5, "bind root skin");
    assert_mat_close(skin[1], Mat4::IDENTITY, 1e-5, "bind child skin");
}

#[test]
fn rle_decode_and_hierarchy_at_known_cycles() {
    let model = synthetic_model();
    // wave01 anim 0: 3 frames at 10 fps; root X anim frames [0,4,8]*0.5
    // plus bind X=1; yaw tracks [0,1,2]*0.5 rad; child RAWPOS (0.25,2,0).
    let p0 = model.evaluate_sequence(0, 0.0, &[]);
    assert!((p0.local[0].pos - Vec3::new(1.0, 0.0, 0.0)).length() < 1e-5);
    assert!(p0.local[0].rot.angle_between(Quat::IDENTITY) < 1e-5);
    let expected_child0 = Mat4::from_translation(Vec3::new(1.0, 0.0, 0.0))
        * Mat4::from_translation(Vec3::new(0.25, 2.0, 0.0));
    assert_mat_close(p0.world[1], expected_child0, 1e-4, "child frame 0");

    // Mid frame (cycle 0.25 → fFrame = 0.5): root X = 1 + 1 = 2, yaw =
    // 0.25 rad (frame 0 yaw 0 → frame 1 yaw 0.5 rad), linear blend.
    let pmid = model.evaluate_sequence(0, 0.25, &[]);
    let expect_pos = Vec3::new(2.0, 0.0, 0.0);
    assert!(
        (pmid.local[0].pos - expect_pos).length() < 1e-4,
        "{:?}",
        pmid.local[0].pos
    );
    assert!((pmid.local[0].rot.angle_between(Quat::from_rotation_z(0.25))).abs() < 1e-4);

    // Cycle 0.5 → frame 1: root X = 3, yaw = 0.5 rad.
    let p1 = model.evaluate_sequence(0, 0.5, &[]);
    assert!((p1.local[0].pos - Vec3::new(3.0, 0.0, 0.0)).length() < 1e-4);
    assert!(p1.local[0].rot.angle_between(Quat::from_rotation_z(0.5)) < 1e-4);
    let root_world =
        Mat4::from_rotation_translation(Quat::from_rotation_z(0.5), Vec3::new(3.0, 0.0, 0.0));
    let expect_child = root_world * Mat4::from_translation(Vec3::new(0.25, 2.0, 0.0));
    assert_mat_close(p1.world[1], expect_child, 1e-4, "child frame 1");
    let expect_attach = expect_child * Mat4::from_translation(Vec3::new(0.0, 0.0, 5.0));
    let attach = model
        .attachment_matrix_named("muzzle", &p1.world)
        .expect("muzzle attachment");
    assert_mat_close(attach, expect_attach, 1e-4, "attachment frame 1");
    let attach2 = model.attachment_matrix(0, &p1.world).expect("attachment 0");
    assert_mat_close(attach2, expect_attach, 1e-4, "attachment index 0");

    // Looping sequence wraps cycle 1.0 back to the first frame.
    let p_wrap = model.evaluate_sequence(0, 1.0, &[]);
    assert!((p_wrap.local[0].pos - Vec3::new(1.0, 0.0, 0.0)).length() < 1e-4);
    assert!(p_wrap.local[0].rot.angle_between(Quat::IDENTITY) < 1e-4);
    // Cycle just below 1.0 approaches the last frame: X ≈ 5, yaw ≈ 0.998.
    let p_last = model.evaluate_sequence(0, 0.999, &[]);
    assert!(
        (p_last.local[0].pos.x - 4.992).abs() < 0.02,
        "{:?}",
        p_last.local[0].pos
    );
    assert!(
        p_last.local[0]
            .rot
            .angle_between(Quat::from_rotation_z(0.998))
            < 0.01
    );

    // Skinning matrix at cycle 0.5 transforms the bind child vertex like
    // the animated world matrix composed with pose_to_bone.
    let expected_skin_child = p1.world[1]
        * Mat4::from_cols_array(&[
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -1.0, -2.0, 0.0, 1.0,
        ]);
    assert_mat_close(
        p1.skinning[1],
        expected_skin_child,
        1e-4,
        "child skin matrix",
    );
    for m in &p1.skinning {
        for v in m.to_cols_array() {
            assert!(v.is_finite());
        }
    }
    assert_finite_mats(&p1.world, "p1 world");
}

#[test]
fn rle_blocks_blend_and_repeat_across_frames() {
    let model = synthetic_model();
    // hold01 (sequence 1 → anim 1, 5 frames): X frames raw [0, 8, 16, 16, 16].
    let at = |cycle: f32| model.evaluate_sequence(1, cycle, &[]).local[0];
    // cycle 0.25 → fFrame = 1.0 → frame 1: raw 8*0.5 + 1 = 5.
    assert!((at(0.25).pos.x - 5.0).abs() < 1e-4);
    // cycle 0.375 → fFrame = 1.5 → lerp(frame1=4, frame2=8)+1 = 7.
    assert!((at(0.375).pos.x - 7.0).abs() < 1e-4);
    // cycle 0.75 → fFrame = 3.0 → repeated block value raw 16*0.5+1=9.
    assert!((at(0.75).pos.x - 9.0).abs() < 1e-4);
    // yaw constant track: [1]*5 * 0.5 = 0.5 rad at every cycle.
    assert!(at(0.6).rot.angle_between(Quat::from_rotation_z(0.5)) < 1e-4);
}

#[test]
fn blend_grid_picks_endpoints_and_midpoint() {
    let model = synthetic_model();
    // blend01 (seq 2, grid 2x1 param 0) blends anim 0 (wave) and anim 1 (hold).
    let a = model.evaluate_sequence(2, 0.0, &[0.0]);
    let b = model.evaluate_sequence(2, 0.0, &[1.0]);
    let reference_a = model.evaluate_sequence(0, 0.0, &[]);
    let reference_b = model.evaluate_sequence(1, 0.0, &[]);
    assert!((a.local[0].pos - reference_a.local[0].pos).length() < 1e-4);
    assert!((b.local[0].pos - reference_b.local[0].pos).length() < 1e-4);
    let mid = model.evaluate_sequence(2, 0.0, &[0.5]);
    // At cycle 0 both endpoint root positions are equal (1,0,0); rotations
    // differ (0 vs 0.5 rad), so the midpoint must average to 0.25 rad.
    assert!((mid.local[0].pos - Vec3::new(1.0, 0.0, 0.0)).length() < 1e-4);
    let expected_q = Quat::from_rotation_z(0.25);
    let dot = mid.local[0].rot.dot(expected_q).abs().clamp(0.0, 1.0);
    assert!(dot > 0.9999, "blend grid midpoint rot {dot}");
    assert_finite_mats(&mid.world, "blend mid world");
}

#[test]
fn weight_list_mask_keeps_masked_bones_at_bind() {
    let model = synthetic_model();
    let masked = model.evaluate_sequence(3, 0.5, &[]);
    // Root is animated (weight 1): X = 3, yaw 0.5.
    assert!((masked.local[0].pos - Vec3::new(3.0, 0.0, 0.0)).length() < 1e-4);
    // Child has weight 0 → bind local transform (0,2,0), not the RAWPOS
    // (0.25,2,0) from the animation.
    assert!((masked.local[1].pos - Vec3::new(0.0, 2.0, 0.0)).length() < 1e-4);
    assert!(masked.local[1].rot.angle_between(Quat::IDENTITY) < 1e-5);
}

#[test]
fn sequence_lookup_and_activity_normalization() {
    let model = synthetic_model();
    assert_eq!(model.sequence_by_name("wave01"), Some(0));
    assert_eq!(model.sequence_by_name("WAVE01"), Some(0));
    assert_eq!(model.sequence_by_name("nope"), None);
    assert_eq!(model.sequence_by_activity("ACT_WAVE"), Some(0));
    assert_eq!(model.sequence_by_activity("wave"), Some(0));
    assert_eq!(model.sequence_by_activity("act_hold"), Some(1));
    assert_eq!(model.sequences_for_activity("ACT_BLEND"), vec![2]);
    assert_eq!(model.sequence_by_activity("does_not_exist"), None);
    assert_eq!(
        model.select_weighted_sequence("ACT_WAVE", Some(0), 0.5),
        Some(0)
    );
}

#[test]
fn anim_instance_loops_drains_events_and_crossfades() {
    let model = synthetic_model();
    let mut instance = AnimInstance::new(Arc::clone(&model));
    // Bind pose before any sequence is selected.
    assert_eq!(instance.sequence(), None);
    assert_mat_close(
        instance.skinning_matrices()[0],
        Mat4::IDENTITY,
        1e-5,
        "new skin",
    );
    assert!(instance.play_activity("ACT_WAVE"));
    assert_eq!(instance.sequence(), Some(0));
    assert!(
        (instance.duration() - 0.3).abs() < 1e-5,
        "3 frames at 10 fps"
    );
    assert_eq!(instance.take_events(), Vec::new());
    let evs = instance.take_events();
    assert!(evs.is_empty());

    // advance(dt): cycle increases by dt / 0.3. 0.16s lands at cycle 0.533,
    // crossing the cycle-0.33 and cycle-0.5 events in order.
    instance.advance(0.16);
    assert!((instance.cycle() - 0.16 / 0.3).abs() < 1e-4);
    let events = instance.take_events();
    assert_eq!(events.len(), 2, "{events:?}");
    assert_eq!(events[0].event, 10);
    assert_eq!(events[0].event_name, "AE_ZERO");
    assert_eq!(events[0].options, "zero");
    assert_eq!(events[0].sequence, 0);
    assert_eq!(events[1].event, 11);
    assert_eq!(events[1].event_name, "AE_HALF");
    assert_eq!(events[1].options, "half");

    // Keep advancing: loop wrap fires both events again in crossing order.
    let mut fired = Vec::new();
    for _ in 0..40 {
        instance.advance(0.02);
        for ev in instance.take_events() {
            fired.push((ev.event, ev.cycle));
        }
    }
    // Total simulated time 0.96s = 3.2 cycles → each event fires 3 times
    // overall; two more firings of each happened in this loop.
    let half_count = fired.iter().filter(|(id, _)| *id == 11).count();
    let zero_count = fired.iter().filter(|(id, _)| *id == 10).count();
    assert_eq!(zero_count, 2, "{fired:?}");
    assert_eq!(half_count, 2, "{fired:?}");
    // Within each wrapped cycle the 0.33 event fires before the 0.5 one.
    let first_zero = fired.iter().position(|(id, _)| *id == 10).unwrap();
    let first_half = fired.iter().position(|(id, _)| *id == 11).unwrap();
    assert!(first_zero < first_half, "{fired:?}");

    // Crossfade from wave01 into hold01 over 0.2s.
    let mut inst = AnimInstance::new(Arc::clone(&model));
    assert!(inst.play_sequence(0));
    let before = inst.local_pose().to_vec();
    assert!(inst.crossfade_to(1, 0.2));
    assert_eq!(inst.sequence(), Some(1));
    assert!(inst.fade_active());
    // At elapsed 0 the pose equals the frozen outgoing pose.
    for (got, want) in inst.local_pose().iter().zip(&before) {
        assert!((got.pos - want.pos).length() < 1e-4);
        assert!(got.rot.angle_between(want.rot) < 1e-3);
    }
    inst.advance(0.1);
    assert!(inst.fade_active());
    inst.advance(0.1);
    assert!(!inst.fade_active(), "fade completes after 0.2s");
    let after = instance_for_seq(&model, 1, inst.cycle());
    for (got, want) in inst.local_pose().iter().zip(&after) {
        assert!((got.pos - want.pos).length() < 1e-3, "{got:?} vs {want:?}");
        assert!(got.rot.angle_between(want.rot) < 1e-2);
    }

    // Non-looping playback clamps at cycle 1 and reports finished.
    assert!(inst.play(0, false));
    inst.advance(1.0);
    assert!(inst.is_finished());
    assert_eq!(inst.cycle(), 1.0);
    assert_finite_pose(inst.local_pose(), "after clamp");
    assert_finite_mats(inst.skinning_matrices(), "after clamp skin");
}

fn instance_for_seq(model: &Arc<StudioModel>, seq: usize, cycle: f32) -> Vec<BoneTransform> {
    let mut inst = AnimInstance::new(Arc::clone(model));
    assert!(inst.play_sequence(seq));
    inst.set_cycle(cycle);
    inst.local_pose().to_vec()
}

// ===========================================================================
// HL2_DIR-gated real-content tests
// ===========================================================================

fn hl2_dir() -> Option<std::path::PathBuf> {
    std::env::var_os("HL2_DIR")
        .filter(|v| !v.is_empty())
        .map(std::path::PathBuf::from)
}

fn load_real_model(archive: &asset_vpk::VpkArchive, path: &str) -> Result<StudioModel, String> {
    let lower = path.replace('\\', "/").to_lowercase();
    let base = lower
        .strip_suffix(".mdl")
        .map(str::to_string)
        .unwrap_or(lower);
    let mdl = archive
        .read_path(&format!("{base}.mdl"))
        .map_err(|e| format!("{path}: mdl: {e}"))?;
    let vvd = archive
        .read_path(&format!("{base}.vvd"))
        .map_err(|e| format!("{path}: vvd: {e}"))?;
    let vtx_path = if archive.find(&format!("{base}.dx90.vtx")).is_some() {
        format!("{base}.dx90.vtx")
    } else {
        format!("{base}.vtx")
    };
    let vtx = archive
        .read_path(&vtx_path)
        .map_err(|e| format!("{path}: vtx: {e}"))?;
    let mut read = |wanted: &str| -> Option<Vec<u8>> {
        let key = normalize_asset_path(wanted);
        archive
            .read_path(&key)
            .ok()
            .or_else(|| archive.read_path(&format!("materials/{key}")).ok())
    };
    StudioModel::load(&mdl, &vvd, &vtx, &mut read).map_err(|e| format!("{path}: {e}"))
}

fn skinned_bbox(model: &StudioModel, skin: &[Mat4]) -> ([f32; 3], [f32; 3]) {
    let mut min = [f32::INFINITY; 3];
    let mut max = [f32::NEG_INFINITY; 3];
    for mesh in &model.meshes {
        for (vi, pos) in mesh.positions.iter().enumerate() {
            let p = Vec3::from_array(*pos);
            let mut out = Vec3::ZERO;
            for k in 0..4 {
                let w = mesh.bone_weights[vi][k];
                if w > 0.0 {
                    let bone = usize::from(mesh.bone_indices[vi][k]);
                    let m = skin.get(bone).copied().unwrap_or(Mat4::IDENTITY);
                    out += m.transform_point3(p) * w;
                }
            }
            for c in 0..3 {
                min[c] = min[c].min(out[c]);
                max[c] = max[c].max(out[c]);
            }
        }
    }
    (min, max)
}

fn check_pose_inside_sequence_bb(
    model: &StudioModel,
    seq_name: &str,
    cycle: f32,
    pose_params: &[f32],
) {
    let seq_idx = model
        .sequence_by_name(seq_name)
        .unwrap_or_else(|| panic!("sequence {seq_name} not found"));
    let seq = &model.sequences()[seq_idx];
    let pose = model.evaluate_sequence(seq_idx, cycle, pose_params);
    assert_finite_pose(&pose.local, seq_name);
    assert_finite_mats(&pose.world, seq_name);
    assert_finite_mats(&pose.skinning, seq_name);
    let (min, max) = skinned_bbox(model, &pose.skinning);
    // Sequence BBs are conservative; skinned vertices should stay inside
    // with a small skinning/rounding margin on each side.
    let margin = 2.0f32;
    for c in 0..3 {
        assert!(
            min[c] >= seq.bb_min[c] - margin && max[c] <= seq.bb_max[c] + margin,
            "{seq_name} at cycle {cycle}: bbox axis {c} [{}, {}] outside seq bb [{}, {}]",
            min[c],
            max[c],
            seq.bb_min[c],
            seq.bb_max[c]
        );
    }
}

#[test]
fn hl2_real_viewmodel_models_animate() {
    let Some(hl2) = hl2_dir() else {
        eprintln!("HL2_DIR unset: skipping real viewmodel animation test");
        return;
    };
    let archive = asset_vpk::VpkArchive::open(hl2.join("hl2").join("hl2_misc_dir.vpk"))
        .expect("open hl2_misc VPK");
    for path in [
        "models/weapons/v_crowbar.mdl",
        "models/weapons/v_pistol.mdl",
        "models/weapons/v_smg1.mdl",
        "models/weapons/v_shotgun.mdl",
    ] {
        let model = load_real_model(&archive, path).unwrap_or_else(|e| panic!("load {path}: {e}"));
        assert_eq!(model.stats.bad_tracks, 0, "{path}: bad tracks");
        assert_eq!(model.stats.clips_without_data, 0, "{path}: missing clips");
        for activity in ["ACT_VM_IDLE", "ACT_VM_DRAW"] {
            let idx = model
                .sequence_by_activity(activity)
                .unwrap_or_else(|| panic!("{path}: missing {activity}"));
            assert!(
                model.sequences()[idx].is_looping() == (activity == "ACT_VM_IDLE"),
                "{path}: {activity} looping flag"
            );
        }
        if path.contains("pistol") {
            assert!(
                model.sequence_by_activity("ACT_VM_RELOAD").is_some(),
                "{path}: reload"
            );
            assert!(
                model.sequence_by_activity("ACT_VM_HOLSTER").is_some(),
                "{path}: holster"
            );
            assert!(
                model.sequence_by_activity("ACT_VM_PRIMARYATTACK").is_some(),
                "{path}: fire"
            );
        }
        if path.contains("smg1") || path.contains("shotgun") {
            assert!(
                model.sequence_by_activity("ACT_VM_RELOAD").is_some(),
                "{path}: reload"
            );
            assert!(
                model.sequence_by_activity("ACT_VM_PRIMARYATTACK").is_some(),
                "{path}: fire"
            );
        }
        if path.contains("crowbar") {
            assert!(
                model.sequence_by_activity("ACT_VM_HOLSTER").is_some(),
                "{path}: holster"
            );
            assert!(
                model.sequence_by_activity("ACT_VM_DRAW").is_some(),
                "{path}: draw"
            );
        }
        // Sample idle and fire/recoil frames; skinned bbox stays inside the
        // authored sequence BB (scale: viewmodel sequence BBs are authored
        // in the camera-local pose space).
        let idle = model.sequence_by_activity("ACT_VM_IDLE").unwrap();
        let idle_name = model.sequences()[idle].label.clone();
        check_pose_inside_sequence_bb(&model, &idle_name, 0.0, &[]);
        check_pose_inside_sequence_bb(&model, &idle_name, 0.5, &[]);
        let idle_pose = model.evaluate_sequence(idle, 0.0, &[]);
        let idle_pose_mid = model.evaluate_sequence(idle, 0.5, &[]);
        // The idle animation actually animates (pose differs from bind).
        let bind = model.bind_pose();
        let bind_diff: f32 = idle_pose
            .local
            .iter()
            .zip(&bind)
            .map(|(a, b)| (a.pos - b.pos).length())
            .sum();
        assert!(bind_diff > 0.01, "{path}: idle equals bind pose");
        assert_finite_pose(&idle_pose_mid.local, "idle mid");

        let mut instance = AnimInstance::new(Arc::new(model));
        assert!(instance.play_activity("ACT_VM_DRAW"));
        instance.advance(0.05);
        assert_finite_mats(instance.skinning_matrices(), path);
        let draw_done = instance.is_finished();
        let duration = instance.duration();
        instance.advance(duration + 0.1);
        assert!(draw_done || instance.is_finished(), "{path}: draw finishes");

        let model = instance.model();
        eprintln!(
            "{path}: bones={} seqs={} anims={} meshes={} idle_dur={:.2}s",
            model.bones().len(),
            model.sequences().len(),
            model.animations.len(),
            model.meshes.len(),
            model.sequence_duration(idle)
        );
    }
}

#[test]
fn hl2_real_npc_models_animate() {
    let Some(hl2) = hl2_dir() else {
        eprintln!("HL2_DIR unset: skipping real NPC animation test");
        return;
    };
    let archive = asset_vpk::VpkArchive::open(hl2.join("hl2").join("hl2_misc_dir.vpk"))
        .expect("open hl2_misc VPK");

    // ---- zombie/classic.mdl: inline sequences + external .ani blocks ----
    let zombie = load_real_model(&archive, "models/zombie/classic.mdl").expect("load zombie");
    assert_eq!(zombie.stats.missing_includes, 0);
    assert_eq!(zombie.stats.missing_anim_blocks, 0, "zombie ANI resolved");
    assert_eq!(zombie.stats.clips_without_data, 0, "zombie clips resolved");
    assert_eq!(zombie.stats.bad_tracks, 0, "zombie tracks valid");
    for activity in [
        "ACT_IDLE",
        "ACT_WALK",
        "ACT_MELEE_ATTACK1",
        "ACT_DIERAGDOLL",
    ] {
        assert!(
            zombie.sequence_by_activity(activity).is_some(),
            "zombie missing {activity}"
        );
    }
    // Weighted melee variants: weights present and current exclusion works.
    let attacks = zombie.sequences_for_activity("ACT_MELEE_ATTACK1");
    assert!(attacks.len() >= 2, "zombie melee variants: {attacks:?}");
    let first = zombie
        .select_weighted_sequence("ACT_MELEE_ATTACK1", None, 0.0)
        .unwrap();
    let last = zombie
        .select_weighted_sequence("ACT_MELEE_ATTACK1", None, 0.99)
        .unwrap();
    assert_eq!(first, *attacks.first().unwrap());
    assert_eq!(last, *attacks.last().unwrap());
    let excluded = zombie
        .select_weighted_sequence("ACT_MELEE_ATTACK1", Some(first), 0.0)
        .unwrap();
    assert_ne!(excluded, first);
    // Idle 0 and mid-cycle are finite, animated and inside the authored BB.
    let idle_idx = zombie.sequence_by_activity("ACT_IDLE").unwrap();
    let idle_name = zombie.sequences()[idle_idx].label.clone();
    check_pose_inside_sequence_bb(&zombie, &idle_name, 0.0, &[]);
    check_pose_inside_sequence_bb(&zombie, &idle_name, 0.5, &[]);
    let p0 = zombie.evaluate_sequence(idle_idx, 0.0, &[]);
    let p1 = zombie.evaluate_sequence(idle_idx, 0.5, &[]);
    let motion: f32 = p0
        .local
        .iter()
        .zip(&p1.local)
        .map(|(a, b)| (a.pos - b.pos).length())
        .sum();
    assert!(
        motion > 1e-4,
        "zombie idle pose does not move between frames"
    );
    // Attachment matrices (headcrab spawn / eye / muzzle anchors) track
    // the animated skeleton and stay finite.
    assert!(!zombie.attachments().is_empty(), "zombie attachments");
    for att in 0..zombie.attachments().len() {
        let m = zombie
            .attachment_matrix(att, &p1.world)
            .expect("attachment matrix");
        assert!(
            m.to_cols_array().iter().all(|v| v.is_finite()),
            "attachment {att} non-finite"
        );
    }
    // Attack + walk samples exercise the external ANI blocks.
    for activity in ["ACT_WALK", "ACT_MELEE_ATTACK1"] {
        let idx = zombie.sequence_by_activity(activity).unwrap();
        let name = zombie.sequences()[idx].label.clone();
        for cycle in [0.0, 0.37, 0.75] {
            let pose = zombie.evaluate_sequence(idx, cycle, &[]);
            assert_finite_mats(&pose.skinning, &format!("zombie {name} {cycle}"));
        }
    }
    eprintln!(
        "zombie: bones={} seqs={} anims={} meshes={} includes={} missing_ani={} bad_tracks={}",
        zombie.bones().len(),
        zombie.sequences().len(),
        zombie.animations.len(),
        zombie.meshes.len(),
        zombie.stats.includes_loaded,
        zombie.stats.missing_anim_blocks,
        zombie.stats.bad_tracks
    );

    // ---- combine_soldier.mdl: include model + external .ani ----
    let combine =
        load_real_model(&archive, "models/combine_soldier.mdl").expect("load combine_soldier");
    assert_eq!(combine.stats.includes_loaded, 1, "combine anims include");
    assert_eq!(combine.stats.missing_includes, 0);
    assert_eq!(combine.stats.missing_anim_blocks, 0, "combine ANI resolved");
    assert_eq!(combine.stats.bad_tracks, 0, "combine tracks valid");
    assert!(
        combine.sequences().len() >= 100,
        "combine merged sequences: {}",
        combine.sequences().len()
    );
    for activity in [
        "ACT_IDLE",
        "ACT_IDLE_SMG1",
        "ACT_RUN_RIFLE",
        "ACT_WALK_RIFLE",
        "ACT_MELEE_ATTACK1",
        "ACT_RANGE_ATTACK_SMG1",
    ] {
        assert!(
            combine.sequence_by_activity(activity).is_some(),
            "combine missing {activity}"
        );
    }
    let combat_idle = combine
        .sequence_by_activity("ACT_IDLE_SMG1")
        .or_else(|| combine.sequence_by_activity("ACT_IDLE"))
        .unwrap();
    let pose = combine.evaluate_sequence(combat_idle, 0.0, &[]);
    assert_finite_mats(&pose.skinning, "combine idle");
    // Include-model sequence bounding boxes are not reliable for the
    // master skinned mesh (Idle1_SMG1's stored bb clips the arms/back), so
    // check the sampled pose against basic anatomy instead: plausible
    // standing height, skinned deformation differs from the bind pose and
    // two cycles produce different poses.
    let (min, max) = skinned_bbox(&combine, &pose.skinning);
    assert!(
        min[2] > -5.0 && max[2] < 90.0,
        "combine bbox z [{}, {}]",
        min[2],
        max[2]
    );
    assert!(max[2] > 60.0, "combine head height {}", max[2]);
    let bind = combine.bind_pose();
    let bind_diff: f32 = pose
        .local
        .iter()
        .zip(&bind)
        .map(|(a, b)| (a.pos - b.pos).length() + a.rot.angle_between(b.rot))
        .sum();
    assert!(
        bind_diff > 0.1,
        "combine idle equals bind pose ({bind_diff})"
    );
    let mid = combine.evaluate_sequence(combat_idle, 0.5, &[]);
    let motion: f32 = pose
        .local
        .iter()
        .zip(&mid.local)
        .map(|(a, b)| (a.pos - b.pos).length())
        .sum();
    assert!(motion > 1e-4, "combine idle does not move ({motion})");
    // Samples exercise multiple ANI blocks (long sectioned clips).
    let sample_total: f32 = [0.1f32, 0.35, 0.7, 0.95]
        .iter()
        .map(|&c| {
            let p = combine.evaluate_sequence(combat_idle, c, &[]);
            p.local.iter().map(|t| t.pos.length()).sum::<f32>()
        })
        .sum();
    assert!(sample_total.is_finite());
    let mut combine_inst = AnimInstance::new(Arc::new(combine));
    assert!(combine_inst.play_any_activity(&["ACT_IDLE_SMG1", "ACT_IDLE"]));
    assert!(combine_inst.crossfade_to_activity("ACT_RUN_RIFLE", 0.2));
    for _ in 0..30 {
        combine_inst.advance(0.05);
    }
    assert!(!combine_inst.fade_active());
    assert_finite_mats(combine_inst.skinning_matrices(), "combine run");
    let model = combine_inst.model();
    eprintln!(
        "combine: bones={} seqs={} anims={} includes={} bad_tracks={} clips_without_data={}",
        model.bones().len(),
        model.sequences().len(),
        model.animations.len(),
        model.stats.includes_loaded,
        model.stats.bad_tracks,
        model.stats.clips_without_data
    );

    // ---- headcrab.mdl: sectioned animations ----
    let headcrab = load_real_model(&archive, "models/headcrab.mdl").expect("load headcrab");
    assert_eq!(headcrab.stats.missing_anim_blocks, 0);
    assert_eq!(headcrab.stats.bad_tracks, 0, "headcrab tracks valid");
    let hc_idle = headcrab.sequence_by_activity("ACT_IDLE").unwrap();
    let hc_idle_name = headcrab.sequences()[hc_idle].label.clone();
    check_pose_inside_sequence_bb(&headcrab, &hc_idle_name, 0.0, &[]);
    check_pose_inside_sequence_bb(&headcrab, &hc_idle_name, 0.5, &[]);
    // Sample near the end (last-frame special section path).
    check_pose_inside_sequence_bb(&headcrab, &hc_idle_name, 0.999, &[]);
    assert!(
        headcrab
            .animations
            .iter()
            .any(|clip| clip.section_count() > 2),
        "headcrab should have sectioned clips"
    );
    eprintln!(
        "headcrab: bones={} seqs={} anims={} bad_tracks={}",
        headcrab.bones().len(),
        headcrab.sequences().len(),
        headcrab.animations.len(),
        headcrab.stats.bad_tracks
    );

    // ---- antlion.mdl: blend grid over pose param + external ANI ----
    let antlion = load_real_model(&archive, "models/antlion.mdl").expect("load antlion");
    assert_eq!(antlion.stats.missing_anim_blocks, 0);
    assert_eq!(antlion.stats.bad_tracks, 0, "antlion tracks valid");
    assert!(
        antlion.sequence_by_activity("ACT_WALK").is_some(),
        "antlion ACT_WALK"
    );
    let walk = antlion.sequence_by_activity("ACT_WALK").unwrap();
    let walk_seq = &antlion.sequences()[walk];
    assert!(
        walk_seq.group_size[0] > 2,
        "antlion walk should be a blend grid: {:?}",
        walk_seq.group_size
    );
    let param_index = walk_seq.param_index[0];
    assert!(param_index >= 0);
    let param = &antlion.pose_params()[param_index as usize];
    for (label, value) in [
        ("min", param.start),
        ("mid", (param.start + param.end) * 0.5),
        ("max", param.end),
    ] {
        let mut params = vec![0.0f32; antlion.pose_params().len()];
        params[param_index as usize] = value;
        let pose = antlion.evaluate_sequence(walk, 0.3, &params);
        assert_finite_pose(&pose.local, &format!("antlion walk {label}"));
        assert_finite_mats(&pose.skinning, &format!("antlion walk {label}"));
    }
    let mut ant_instance = AnimInstance::new(Arc::new(antlion));
    assert!(ant_instance.play_activity("ACT_IDLE"));
    for _ in 0..10 {
        ant_instance.advance(0.05);
    }
    assert_finite_mats(ant_instance.skinning_matrices(), "antlion idle");
    eprintln!(
        "antlion: bones={} seqs={} anims={} bad_tracks={}",
        ant_instance.model().bones().len(),
        ant_instance.model().sequences().len(),
        ant_instance.model().animations.len(),
        ant_instance.model().stats.bad_tracks
    );
}
