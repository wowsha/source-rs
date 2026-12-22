//! Map entity-lump -> runtime entity records.

use std::collections::{HashMap, HashSet};

use asset_bsp::{BspFile, EntityEntry};
use asset_kv::{KvObject, KvValue};
use engine_core::ids::EntityId;
use glam::{Mat4, Vec3};

use crate::EntityError;
use crate::types::{
    ButtonStateData, CaseState, CounterState, DoorState, DoorStateData, Entity, EntityOutput,
    EntityState, HingedBoxState, Obb, OutputDef, PathTrackState, PointTeleportState, RelayState,
    TimerState, TrackTrainState, TriggerKind, TriggerState,
};

fn finite_vec3(v: [f32; 3]) -> Vec3 {
    let vec = Vec3::from_array(v);
    if vec.is_finite() { vec } else { Vec3::ZERO }
}

fn entity_origin(entity: &EntityEntry) -> Vec3 {
    finite_vec3(entity.origin().unwrap_or([0.0, 0.0, 0.0]))
}

fn entity_angles(entity: &EntityEntry) -> [f32; 3] {
    let angles = entity.angles().unwrap_or([0.0, 0.0, 0.0]);
    if angles.iter().all(|a| a.is_finite()) {
        angles
    } else {
        [0.0, 0.0, 0.0]
    }
}

fn parse_spawnflags(fields: &KvObject) -> u32 {
    let raw = fields.get_i64("spawnflags").unwrap_or(0);
    if raw < 0 { 0 } else { raw as u32 }
}

pub(crate) fn parse_start_disabled(fields: &KvObject) -> bool {
    match fields.get_bool("StartDisabled") {
        Some(b) => b,
        None => fields.get_i64("StartDisabled").unwrap_or(0) != 0,
    }
}

fn parse_model_bounds(fields: &KvObject, models: &[asset_bsp::DModel]) -> Option<(Vec3, Vec3)> {
    let model = fields.get_str("model")?.trim();
    let index = model.strip_prefix('*')?.trim().parse::<usize>().ok()?;
    if index == 0 {
        return None;
    }
    let dmodel = models.get(index)?;
    let mins = Vec3::from_array(dmodel.mins);
    let maxs = Vec3::from_array(dmodel.maxs);
    if !mins.is_finite() || !maxs.is_finite() {
        return None;
    }
    Some((mins.min(maxs), mins.max(maxs)))
}

/// Source `AngleVectors` forward direction for a QAngle
/// `[pitch, yaw, roll]` in degrees (column 0 of the entity angle matrix).
pub fn angle_forward(angles: [f32; 3]) -> Vec3 {
    crate::math::angle_forward(angles)
}

fn vector_length_along(dir: Vec3, bounds: Option<(Vec3, Vec3)>) -> f32 {
    match bounds {
        Some((mins, maxs)) => {
            let size = maxs - mins;
            dir.x.abs() * size.x + dir.y.abs() * size.y + dir.z.abs() * size.z
        }
        None => 100.0,
    }
}

fn parse_outputs(fields: &KvObject) -> Vec<EntityOutput> {
    let mut outputs = Vec::new();
    for (key, value) in &fields.entries {
        let Some(raw) = value.as_str() else {
            continue;
        };
        // Source output keys are conventionally `On...`; `math_counter` also
        // exposes `OutValue` (and `OutColor` on color variants). Require
        // `On` + an uppercase/digit next char so unrelated keys are skipped.
        let is_on_output = key.starts_with("On")
            && key.len() > 2
            && (key.as_bytes()[2].is_ascii_uppercase() || key.as_bytes()[2].is_ascii_digit());
        let is_named_output = key.eq_ignore_ascii_case("OutValue")
            || key.eq_ignore_ascii_case("OutValueNoClamp")
            || key.eq_ignore_ascii_case("OutColor");
        if !(is_on_output || is_named_output) {
            continue;
        }
        if let Some(def) = OutputDef::parse(key, raw) {
            outputs.push(EntityOutput::new(def));
        }
    }
    outputs
}

fn parse_case_cases(fields: &KvObject) -> Vec<(u8, String)> {
    let mut cases = Vec::new();
    for n in 1..=16u8 {
        let key = format!("Case{n:02}");
        if let Some(value) = fields.get_str(&key) {
            let trimmed = value.trim();
            if !trimmed.is_empty() {
                cases.push((n, trimmed.to_string()));
            }
        }
    }
    cases
}

fn seed_rng(id: EntityId) -> u64 {
    (u64::from(id.0) + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xD1B5_4A32_D192_ED03
}

/// Extract the entity names referenced by a `point_template` entity from
/// numbered `templateNN` / `TemplateNN` keys (zero-padded or bare numbers),
/// in numeric slot order. Duplicate names are skipped case-insensitively.
pub fn template_entity_names(entity: &Entity) -> Vec<String> {
    let mut slots: Vec<(u32, usize, String)> = Vec::new();
    for (order, (key, value)) in entity.keyvalues.entries.iter().enumerate() {
        let lower = key.to_ascii_lowercase();
        let Some(rest) = lower.strip_prefix("template") else {
            continue;
        };
        if rest.is_empty() || !rest.bytes().all(|b| b.is_ascii_digit()) {
            continue;
        }
        let Ok(slot) = rest.parse::<u32>() else {
            continue;
        };
        let Some(raw) = value.as_str() else {
            continue;
        };
        let name = raw.trim();
        if name.is_empty() {
            continue;
        }
        slots.push((slot, order, name.to_string()));
    }
    slots.sort_by_key(|(slot, order, _)| (*slot, *order));
    let mut names: Vec<String> = Vec::new();
    for (_, _, name) in slots {
        if !names
            .iter()
            .any(|existing| existing.eq_ignore_ascii_case(&name))
        {
            names.push(name);
        }
    }
    names
}

/// All entities referenced by a `point_template`'s template slots (including
/// `prefix*` wildcard names), used to mark latent template source entities
/// at map load.
pub(crate) fn collect_template_source_ids(entities: &[Entity]) -> HashSet<EntityId> {
    let mut sources = HashSet::new();
    for template in entities {
        if template.classname != "point_template" {
            continue;
        }
        for name in template_entity_names(template) {
            let lower = name.trim().to_ascii_lowercase();
            if lower.is_empty() {
                continue;
            }
            for entity in entities {
                if entity.id == template.id || entity.targetname.is_empty() {
                    continue;
                }
                let target = entity.targetname_lower();
                let matched = if lower == "*" {
                    !target.is_empty()
                } else if let Some(prefix) = lower.strip_suffix('*') {
                    target.starts_with(prefix)
                } else {
                    target == lower
                };
                if matched {
                    sources.insert(entity.id);
                }
            }
        }
    }
    sources
}

fn set_keyvalue(fields: &mut KvObject, key: &str, value: String) {
    if let Some((_, existing)) = fields
        .entries
        .iter_mut()
        .find(|(k, _)| k.eq_ignore_ascii_case(key))
    {
        *existing = KvValue::Str(value);
    } else {
        fields.entries.push((key.to_string(), KvValue::Str(value)));
    }
}

/// Build a fresh runtime entity record from a latent template source entity,
/// relocated to `origin` / `angles`. Output state is reset and parent links
/// are left for the spawner to resolve against the new entity batch.
pub(crate) fn clone_template_entity(
    source: &Entity,
    new_id: EntityId,
    origin: Vec3,
    angles: [f32; 3],
) -> Entity {
    let mut fields = source.keyvalues.clone();
    set_keyvalue(
        &mut fields,
        "origin",
        format!("{} {} {}", origin.x, origin.y, origin.z),
    );
    set_keyvalue(
        &mut fields,
        "angles",
        format!("{} {} {}", angles[0], angles[1], angles[2]),
    );
    let spawn_flags = parse_spawnflags(&fields);
    let start_disabled = parse_start_disabled(&fields);
    let base_transform = crate::math::entity_transform(origin.to_array(), angles);
    let outputs = source
        .outputs
        .iter()
        .map(|output| EntityOutput::new(output.def.clone()))
        .collect();
    let state = build_state(
        new_id,
        &source.classname,
        &fields,
        spawn_flags,
        start_disabled,
        source.model_bounds,
        base_transform,
    );
    Entity {
        id: new_id,
        classname: source.classname.clone(),
        targetname: source.targetname.clone(),
        keyvalues: fields,
        origin,
        angles,
        spawn_flags,
        model: source.model.clone(),
        parentname: source.parentname.clone(),
        parent: None,
        parent_offset: Vec3::ZERO,
        base_transform,
        transform: base_transform,
        world_origin: origin,
        model_bounds: source.model_bounds,
        outputs,
        state,
    }
}

pub(crate) fn parse_map(bsp: &BspFile) -> Result<Vec<Entity>, EntityError> {
    let entries = bsp.entities()?;
    let models = bsp.models().map(|m| m.to_vec()).unwrap_or_default();
    Ok(parse_entries(&entries, &models))
}

/// Convert parsed entity-lump blocks into runtime entity records using the
/// BSP model table for brush-model bounds.
pub(crate) fn parse_entries(entries: &[EntityEntry], models: &[asset_bsp::DModel]) -> Vec<Entity> {
    let mut entities = Vec::with_capacity(entries.len());

    for (index, entry) in entries.iter().enumerate() {
        let id = EntityId(index as u32);
        let classname = entry
            .classname()
            .map(|c| c.trim().to_ascii_lowercase())
            .unwrap_or_default();
        let targetname = entry
            .targetname()
            .map(|s| s.trim().to_string())
            .unwrap_or_default();
        let origin = entity_origin(entry);
        let angles = entity_angles(entry);
        let spawn_flags = parse_spawnflags(&entry.fields);
        let start_disabled = parse_start_disabled(&entry.fields);
        let model = entry
            .get_str("model")
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let parentname = entry
            .get_str("parentname")
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let model_bounds = parse_model_bounds(&entry.fields, models);
        let base_transform = crate::math::entity_transform(origin.to_array(), angles);
        let outputs = parse_outputs(&entry.fields);

        let state = build_state(
            id,
            &classname,
            &entry.fields,
            spawn_flags,
            start_disabled,
            model_bounds,
            base_transform,
        );

        entities.push(Entity {
            id,
            classname,
            targetname,
            keyvalues: entry.fields.clone(),
            origin,
            angles,
            spawn_flags,
            model,
            parentname,
            parent: None,
            parent_offset: Vec3::ZERO,
            base_transform,
            transform: base_transform,
            world_origin: origin,
            model_bounds,
            outputs,
            state,
        });
    }
    entities
}

pub(crate) fn build_state(
    id: EntityId,
    classname: &str,
    fields: &KvObject,
    spawn_flags: u32,
    start_disabled: bool,
    model_bounds: Option<(Vec3, Vec3)>,
    base_transform: Mat4,
) -> EntityState {
    match classname {
        "logic_relay" => EntityState::Relay(RelayState {
            enabled: !start_disabled,
            remove_on_fire: spawn_flags & 0x001 != 0,
            fast_retrigger: spawn_flags & 0x002 != 0,
            removed: false,
        }),
        "logic_auto" => EntityState::Auto {
            fired: false,
            remove_on_fire: spawn_flags & 0x001 != 0,
        },
        "logic_timer" => {
            let refire = fields
                .get_f32("RefireTime")
                .filter(|v| v.is_finite() && *v >= 0.0)
                .unwrap_or(1.0);
            EntityState::Timer(TimerState {
                enabled: !start_disabled,
                refire,
                remaining: refire,
            })
        }
        "math_counter" => {
            let min = fields
                .get_f32("min")
                .filter(|v| v.is_finite())
                .unwrap_or(0.0);
            let max = fields
                .get_f32("max")
                .filter(|v| v.is_finite())
                .unwrap_or(0.0);
            let raw_start = fields
                .get_f32("startvalue")
                .filter(|v| v.is_finite())
                .unwrap_or(0.0);
            let value = if max > min {
                raw_start.clamp(min, max)
            } else {
                raw_start
            };
            EntityState::Counter(CounterState {
                value,
                min,
                max,
                enabled: !start_disabled,
            })
        }
        "logic_case" => EntityState::Case(CaseState {
            cases: parse_case_cases(fields),
            rng: seed_rng(id),
        }),
        "trigger_multiple" | "trigger_once" | "trigger_changelevel" | "trigger_hurt" => {
            let kind = match classname {
                "trigger_once" => TriggerKind::Once,
                "trigger_changelevel" => TriggerKind::ChangeLevel,
                "trigger_hurt" => TriggerKind::Hurt,
                _ => TriggerKind::Multiple,
            };
            let mut wait = fields
                .get_f32("wait")
                .filter(|v| v.is_finite())
                .unwrap_or(1.0);
            // Source `CTriggerMultiple::Spawn`: wait == 0 becomes 0.2s.
            if classname == "trigger_multiple" && wait == 0.0 {
                wait = 0.2;
            }
            let volume =
                model_bounds.map(|(mins, maxs)| Obb::from_local_aabb(mins, maxs, base_transform));
            EntityState::Trigger(TriggerState {
                kind,
                enabled: !start_disabled,
                fired_once: false,
                wait: if wait > 0.0 { wait } else { 0.0 },
                next_refire: 0.0,
                damage: fields
                    .get_f32("damage")
                    .filter(|v| v.is_finite())
                    .unwrap_or(10.0),
                damage_type: fields.get_i64("damagetype").unwrap_or(0) as i32,
                hurt_next: 0.0,
                changelevel_map: fields
                    .get_str("map")
                    .map(|s| s.trim().to_string())
                    .unwrap_or_default(),
                landmark: fields
                    .get_str("landmark")
                    .map(|s| s.trim().to_string())
                    .unwrap_or_default(),
                touching: Default::default(),
                volume,
            })
        }
        "func_door" | "func_door_rotating" => EntityState::Door(build_door(
            fields,
            spawn_flags,
            model_bounds,
            classname == "func_door_rotating",
            false,
        )),
        "prop_door_rotating" => {
            EntityState::Door(build_door(fields, spawn_flags, model_bounds, true, true))
        }
        "func_button" => EntityState::Button(build_button(fields, spawn_flags, model_bounds)),
        "func_tracktrain" => {
            let target_name = fields
                .get_str("target")
                .map(|s| s.trim().to_string())
                .unwrap_or_default();
            let max_speed = fields
                .get_f32("startspeed")
                .filter(|v| v.is_finite() && *v > 0.0)
                .unwrap_or(100.0);
            let wheels = fields
                .get_f32("wheels")
                .filter(|v| v.is_finite())
                .unwrap_or(0.0)
                .max(0.0);
            let height = fields
                .get_f32("height")
                .filter(|v| v.is_finite())
                .unwrap_or(0.0);
            EntityState::TrackTrain(TrackTrainState {
                target_name,
                max_speed,
                speed: 0.0,
                old_speed: 0.0,
                wheels,
                height,
                orientation_type: fields.get_i64("orientationtype").unwrap_or(1) as i32,
                velocity_type: fields.get_i64("velocitytype").unwrap_or(0) as i32,
                current_node: None,
                next_node: None,
                current_origin: Vec3::ZERO,
                current_yaw: 0.0,
                initialized: false,
                distance_travelled: 0.0,
            })
        }
        "path_track" => EntityState::PathTrack(PathTrackState {
            target_name: fields
                .get_str("target")
                .map(|s| s.trim().to_string())
                .unwrap_or_default(),
        }),
        "point_teleport" => EntityState::PointTeleport(PointTeleportState {
            target_name: fields
                .get_str("target")
                .map(|s| s.trim().to_string())
                .unwrap_or_default(),
        }),
        _ => EntityState::Inert,
    }
}

fn parse_vec3_text(text: &str) -> Option<Vec3> {
    let mut it = text.split_whitespace();
    let x: f32 = it.next()?.trim().parse().ok()?;
    let y: f32 = it.next()?.trim().parse().ok()?;
    let z: f32 = it.next()?.trim().parse().ok()?;
    let v = Vec3::new(x, y, z);
    v.is_finite().then_some(v)
}

/// Pair each `func_physbox` with a `phys_hinge` whose `attach1` names it,
/// turning it into a rotating [`HingedBoxState`]. The hinge's world
/// `hingeaxis` point defines the vertical (Z) rotation axle through the
/// box; planar friction drives angular damping.
pub(crate) fn resolve_hinged_boxes(entities: &mut [Entity]) {
    let mut hinges: HashMap<String, (Vec3, f32)> = HashMap::new();
    for entity in entities.iter() {
        if entity.classname != "phys_hinge" {
            continue;
        }
        let Some(attach) = entity.key_str("attach1") else {
            continue;
        };
        let attach = attach.trim().to_ascii_lowercase();
        if attach.is_empty() {
            continue;
        }
        let hinge_point = entity
            .key_str("hingeaxis")
            .and_then(parse_vec3_text)
            .unwrap_or(entity.world_origin);
        let friction = entity
            .key_f32("hingefriction")
            .filter(|f| f.is_finite() && *f >= 0.0)
            .unwrap_or(0.0);
        hinges.insert(attach, (hinge_point, friction));
    }
    if hinges.is_empty() {
        return;
    }
    for entity in entities.iter_mut() {
        if entity.classname != "func_physbox" {
            continue;
        }
        let Some((local_mins, local_maxs)) = entity.model_bounds else {
            continue;
        };
        let name = entity.targetname.trim().to_ascii_lowercase();
        let Some(&(hinge_point, friction)) = hinges.get(&name) else {
            continue;
        };
        entity.state = EntityState::HingedBox(HingedBoxState {
            local_mins,
            local_maxs,
            pivot: hinge_point,
            axis: Vec3::Z,
            angle: 0.0,
            angular_velocity: 0.0,
            angular_damping: 1.8 + friction * 0.05,
            max_angular_speed: 14.0,
            inertia: 1.0,
        });
    }
}

fn movedir_vector(fields: &KvObject) -> Vec3 {
    let angles = fields
        .get_str("movedir")
        .and_then(|s| {
            let mut it = s.split_whitespace();
            let x: f32 = it.next()?.parse().ok()?;
            let y: f32 = it.next()?.parse().ok()?;
            let z: f32 = it.next()?.parse().ok()?;
            Some([x, y, z])
        })
        .filter(|a| a.iter().all(|v| v.is_finite()))
        .unwrap_or([0.0, 0.0, 0.0]);
    let dir = angle_forward(angles);
    if dir.length_squared() > 1e-6 {
        dir.normalize()
    } else {
        Vec3::X
    }
}

fn build_door(
    fields: &KvObject,
    spawn_flags: u32,
    model_bounds: Option<(Vec3, Vec3)>,
    rotating: bool,
    prop_door: bool,
) -> DoorStateData {
    let speed = fields
        .get_f32("speed")
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(100.0);
    let wait = if prop_door {
        fields
            .get_f32("returndelay")
            .filter(|v| v.is_finite())
            .unwrap_or(-1.0)
    } else {
        fields
            .get_f32("wait")
            .filter(|v| v.is_finite())
            .unwrap_or(4.0)
    };
    let lip = fields
        .get_f32("lip")
        .filter(|v| v.is_finite())
        .unwrap_or(0.0);
    let spawn_pos = fields.get_i64("spawnpos").unwrap_or(0);
    let start_open = spawn_flags & 0x001 != 0 || (prop_door && matches!(spawn_pos, 1 | 2));
    let locked = spawn_flags & 2048 != 0;
    let no_auto_return = if prop_door {
        wait < 0.0
    } else {
        spawn_flags & 32 != 0
    };
    // `func_door` spawnflags 4 (Non-solid to Player) and 8 (Passable) are
    // non-blocking for the player (`CBaseDoor` collision groups).
    let player_solid = if prop_door {
        true
    } else {
        spawn_flags & 0x0c == 0
    };

    if rotating {
        let axis = if !prop_door && spawn_flags & 64 != 0 {
            Vec3::X
        } else if !prop_door && spawn_flags & 128 != 0 {
            Vec3::Y
        } else {
            Vec3::Z
        };
        let mut distance = fields
            .get_f32("distance")
            .filter(|v| v.is_finite() && v.abs() > 1e-3)
            .unwrap_or(90.0)
            .abs();
        if !prop_door && spawn_flags & 2 != 0 {
            distance = -distance;
        }
        DoorStateData {
            rotating: true,
            move_dir: Vec3::ZERO,
            travel: 0.0,
            axis,
            distance_deg: distance,
            speed,
            wait,
            wait_elapsed: 0.0,
            locked,
            no_auto_return,
            player_solid,
            open_amount: if start_open { 1.0 } else { 0.0 },
            state: if start_open {
                DoorState::Open
            } else {
                DoorState::Closed
            },
        }
    } else {
        let move_dir = movedir_vector(fields);
        let travel = (vector_length_along(move_dir, model_bounds) - lip).max(0.0);
        DoorStateData {
            rotating: false,
            move_dir,
            travel,
            axis: Vec3::Z,
            distance_deg: 0.0,
            speed,
            wait,
            wait_elapsed: 0.0,
            locked,
            no_auto_return,
            player_solid,
            open_amount: if start_open { 1.0 } else { 0.0 },
            state: if start_open {
                DoorState::Open
            } else {
                DoorState::Closed
            },
        }
    }
}

fn build_button(
    fields: &KvObject,
    spawn_flags: u32,
    model_bounds: Option<(Vec3, Vec3)>,
) -> ButtonStateData {
    let speed = fields
        .get_f32("speed")
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(40.0);
    let raw_wait = fields
        .get_f32("wait")
        .filter(|v| v.is_finite())
        .unwrap_or(1.0);
    let wait = if raw_wait == 0.0 { 1.0 } else { raw_wait };
    let lip = fields
        .get_f32("lip")
        .filter(|v| v.is_finite())
        .unwrap_or(0.0);
    let move_dir = movedir_vector(fields);
    let dont_move = spawn_flags & 1 != 0;
    let travel = if dont_move {
        0.0
    } else {
        (vector_length_along(move_dir, model_bounds) - lip).max(0.0)
    };
    ButtonStateData {
        move_dir,
        travel,
        speed,
        wait,
        wait_elapsed: 0.0,
        locked: spawn_flags & 2048 != 0,
        toggle: spawn_flags & 32 != 0,
        stay_pushed: wait < 0.0,
        press_amount: 0.0,
        pressed: false,
        moving_in: false,
        returning: false,
    }
}

/// Index targetnames (lowercase) -> entity ids, and resolve `parentname`.
pub(crate) fn index_entities(entities: &mut [Entity]) -> HashMap<String, Vec<EntityId>> {
    let mut by_name: HashMap<String, Vec<EntityId>> = HashMap::new();
    for entity in entities.iter() {
        if !entity.targetname.is_empty() {
            by_name
                .entry(entity.targetname_lower())
                .or_default()
                .push(entity.id);
        }
    }
    // Resolve parent links after the full name map exists.
    let parents: Vec<(usize, Option<EntityId>, Vec3)> = entities
        .iter()
        .enumerate()
        .map(|(index, entity)| {
            let parent = entity
                .parentname
                .as_ref()
                .and_then(|name| by_name.get(&name.to_ascii_lowercase()))
                .and_then(|ids| ids.first().copied())
                .filter(|parent_id| parent_id.0 as usize != index);
            let offset = parent
                .and_then(|pid| entities.get(pid.0 as usize))
                .map(|p| entity.origin - p.origin)
                .unwrap_or(Vec3::ZERO);
            (index, parent, offset)
        })
        .collect();
    for (index, parent, offset) in parents {
        entities[index].parent = parent;
        entities[index].parent_offset = offset;
    }
    by_name
}
