# Interactables, Physics Props, Loot & Map Transitions

Vertical slice of HL2 interactable map entities for source-rs (no audio).
New code lives in the `engine-interact` crate (headless simulation) and
`crates/app/src/interact.rs` (model loading, combat/HUD/UI bridge and map
transitions); `engine-entities`, `engine-combat`, `gameplay.rs` and `main.rs`
only received small integration hooks.

## Controls

- **Pickups** (`item_healthkit`, `item_healthvial`, `item_battery`,
  `item_suit`, ammo boxes/packs, `weapon_*`): **automatic** on touch /
  proximity. They are only consumed when they actually change something
  (full health/armor/ammo or an owned weapon with full reserve leaves the
  pickup in place). Pickup feedback appears as HUD toasts (`+ 25 HEALTH`,
  `+ 30 PISTOL AMMO`, ...) and `[gameplay] pickup: ...` console lines.
- **Wall stations** (`item_suitcharger`, `item_healthcharger`,
  `func_healthcharger`/`func_recharge` aliases, `item_ammo_crate`):
  **hold `E`** while in range. `item_suitcharger` adds armor, health chargers
  restore health (25/s x `Adjustment`, default supply 100, `MaxSupply`
  respected); holding stops at the cap or when the supply is empty. Ammo
  crates dispense an ammo batch on `E` with a 0.8 s cooldown.
- **Physics props / crates**: push by walking into them (they block the
  player and get pushed), shoot/melee them (weapon hits apply impulses via
  the combat target bridge), or press **`G`** to push/toss the prop the
  player is looking at. Destroying a breakable crate/prop spawns debris
  chunks and loot pickups. Explosive barrels (`oildrum001_explosive` or
  `ExplodeRadius`/`ExplodeDamage` keys) hurt the player within 220 units.
- **Map transitions** (`trigger_changelevel`): walking into the trigger
  starts a 0.25 s fade to black, loads the destination map at runtime,
  restores the player at the matching `info_landmark` (clamped into a
  matching `trigger_transition` brush volume when present, with upward
  nudges out of solid geometry), transfers health/armor/weapons/ammo/clips
  via `CombatCarry`, and fades back in over 0.35 s. `info_player_start` is
  kept as the fallback when the landmark is missing.
- **Existing combat controls** now hit NPCs, physics props, breakable
  crates and breakable brush volumes (`GameplayTargets` replaces
  `NoTargets` in the app loop). F2 shows prop/pickup/station/broken counts;
  F4 dumps every prop, pickup, station and breakable.
- **Map templates**: `point_template` / `env_entity_maker` runtime spawning
  (including template-spawned props/pickups and relocated canal airboats) is
  documented in `docs/TEMPLATES.md`.
- **Vehicles**: when a `prop_vehicle_jeep`/`prop_vehicle_airboat` is in
  range, `E` is intercepted to enter/exit it instead of hold-Use stations;
  elsewhere hold-`E` interactables behave unchanged. See `docs/VEHICLES.md`.
- `--no-entities` still disables the whole gameplay runtime, including
  interactables and transitions. `--map` direct loads create the full
  interactable slice for that map.

## Implemented entity classes

| Map class | Behaviour |
| --- | --- |
| `prop_physics`, `prop_physics_multiplayer` | Dynamic MDL (real LOD0 mesh from content, placeholder box without content), OBB-ish physics (gravity, swept world collision, ground friction, bounce, angular damping, sleep), player push + player block correction, weapon/crowbar/grenade impulse, `G` push. If `health > 0`: breakable (health, debris, `OnDamaged`/`OnBreak` outputs). `ItemClass` or wooden-crate models drop loot. `physdamagescale` ignored. |
| `item_item_crate` | Breakable loot box using `models/items/item_item_crate.mdl` (or `model` key), `ItemClass` + `ItemCount` loot (`item_dynamic_resupply` expands deterministically to health/ammo alternates). Fires `OnBreak` and `OnCacheInteraction`. |
| `func_breakable`, `func_breakable_surf` | Breakable OBB from the brush model bounds/transform with `health`/`material`; targetable by bullets/crowbar/explosions, fires `OnDamaged`/`OnBreak`. When broken, the owning brush model `*N` has its static collision disabled runtime-side (all `CollisionWorld` sweeps/debug hits/terrain/exports and Rapier static colliders) and its dedicated static scene chunks masked out of the render frame (no GPU scene rebuild, textures/lightmaps preserved). Debris uses shipped wood/metal/concrete gibs where mapped and placeholder chunks otherwise. |
| `item_healthkit` | +25 health (cap 100), auto pickup. |
| `item_healthvial` | +10 health, auto pickup. |
| `item_battery` | +15 suit armor (cap 100), auto pickup. |
| `item_suit` | +100 suit armor ("HEV SUIT"), auto pickup. |
| `item_ammo_pistol` / `item_ammo_smg1` / `item_ammo_shotgun` / `item_box_buckshot` / `item_ammo_smg1_grenade` | +30 pistol / +45 SMG1 / +12 buckshot / +1 grenade, auto pickup. `item_ammo_ar2` and `item_ammo_crossbow` map to SMG1 ammo, `item_ammo_357` to pistol ammo (engine-combat has four ammo pools). |
| `weapon_crowbar`, `weapon_pistol`, `weapon_smg1`, `weapon_shotgun` | Grants the weapon (via `CombatState::give_weapon`); duplicates convert to reserve ammo. Other `weapon_*` classes are skipped. |
| `item_suitcharger` | Hold-`E` suit charger (`models/props_combine/suit_charger001.mdl`), armor at 25/s x `Adjustment`, supply 100 (`MaxSupply` override). |
| `item_healthcharger`, `func_healthcharger`, `func_recharge` | Hold-`E` health charger (`models/props_combine/health_charger001.mdl`), health at 25/s x `Adjustment`, supply 100 (`MaxSupply` override). |
| `item_ammo_crate` | Use-`E` ammo crate; `AmmoType` 1=9mm, 2=.357 (pistol pool), 3=SMG1, 4=AR2 (SMG1 pool), 5=buckshot, 6=SMG1 grenade, 7=rockets (SMG1 pool); 0.8 s cooldown; model selected from the shipped `ammocrate_*` meshes. |
| `trigger_changelevel` (+ `info_landmark`, `trigger_transition`) | Faded runtime map transition with landmark/volume landing and `CombatCarry` state transfer. |
| `item_dynamic_resupply` world markers | Skipped as world pickups (444 invisible spawner markers in HL2 maps); only used as crate `ItemClass` loot specs. |
| `prop_dynamic` / `func_physbox` | Not spawned by this slice (decorative/brush movers are separate systems). |

## Map census (shipped HL2, 78 maps)

Entity counts from the BSP entity lump across all `hl2/maps/*.bsp`:

| Class | Total | Maps |
| --- | ---: | ---: |
| `prop_physics` | 5864 | 74 |
| `prop_dynamic` | 1689 | 71 |
| `item_item_crate` | 474 | 52 |
| `item_healthkit` | 291 | 44 |
| `item_healthvial` | 20 | 6 |
| `item_battery` | 141 | 39 |
| `item_suit` | 65 | 65 |
| `item_ammo_crate` | 24 | 18 |
| `item_ammo_pistol` | 41 | 11 |
| `item_ammo_smg1` | 22 | 14 |
| `item_box_buckshot` | 30 | 15 |
| `item_ammo_smg1_grenade` | 55 | 28 |
| `item_suitcharger` | 33 | 23 |
| `item_healthcharger` | 41 | 23 |
| `func_healthcharger` / `func_recharge` | 0 | 0 (HL1-style aliases only) |
| `func_breakable` | 976 | 59 (all brush `*N`) |
| `func_breakable_surf` | 123 | 19 |
| `func_physbox` | 456 | 55 |
| `trigger_changelevel` | 172 | 69 |
| `info_landmark` | 146 | 69 |
| `trigger_transition` | 119 | 51 |
| `weapon_pistol` / `weapon_smg1` / `weapon_shotgun` / `weapon_crowbar` | 77 / 126 / 68 / 62 | 59 / 59 / 43 / 62 |

Spawned interactables (logged as `[gameplay] interactables: ...`):

| Map | Props (breakable) | Pickups | Stations | Breakable brushes |
| --- | --- | ---: | ---: | ---: |
| `d1_trainstation_01` | 178 (8) | 0 | 1 (`item_suitcharger`) | 1 (`window_1_breakable`) |
| `d1_trainstation_02` | 66 (0) | 0 | 0 | 1 |
| `d1_canals_01` | 154 (4) | 13 | 3 | 12 |
| `d2_coast_01` | 56 (2) | 10 | 0 | 2 |
| `d1_town_01` | 165 (25) | 22 | 0 | 4 |

Model evidence: on `d1_trainstation_01` all 42 interactable MDL paths load
from shipped content (43 including the shared placeholder debris cube); the
only fallback is the `@debris` sentinel for spawned break chunks. NPC models
and prop models share the dynamic-model palette (`DynamicModelFrame`).

## Physics trade-offs / limitations

- Deterministic custom rigid-body-ish model, not Rapier: gravity 600 u/s²,
  per-prop swept world-space AABB (the world-space bounds of the rotated
  local box) against `engine-world::CollisionWorld`, horizontal-then-vertical
  sweeps, ground probe, friction, restitution on side/ceiling hits, angular
  damping, sleep after 0.35 s below 4 u/s / 0.3 rad/s. No prop-prop contact
  manifold and no exact rotated OBB contact manifold; rotated props collide
  with a conservative AABB.
- Map props spawn asleep at their authored transform (performance on maps
  with 150-180 props); they wake on player contact, weapon damage or `G`.
- Break debris uses real shipped broken/chunk MDLs for mapped wood, metal
  and concrete breakables; unmapped materials fall back to the shared
  unit-cube placeholder scaled/rotated per chunk.
- Broken brush models (`func_breakable`/`func_breakable_surf`) are disabled
  per model index in `CollisionWorld` (sweeps, debug hits, terrain height,
  physics export all skip them; Rapier static brush colliders are removed)
  and their tagged static scene chunks are hidden through the per-frame
  visibility mask while preserving textures/lightmaps. Non-broken brushes and
  world chunks keep their normal static chunking.
- Breakable `prop_physics` loot defaults to deterministic
  `item_dynamic_resupply` alternates for wooden crates with a `health` key;
  `item_item_crate` uses its authored `ItemClass`/`ItemCount`.
- Station `OnBreak`-style entity outputs for chargers are not fired; only
  breakable outputs (`OnDamaged`, `OnBreak`, `OnCacheInteraction`) are wired.
  Station models are the real shipped charger/ammo-crate MDLs; supply is
  simplified (no respawn timer; ammo crates are infinite with cooldown).
- Pickup proximity inflates item bounds by 10 units; items are consumed only
  when their effect changes combat state.
- Destroyed breakable remains, break debris chunks and dead ragdoll bodies
  have deterministic lifetimes plus look-away despawning (minimum age, unseen
  grace with frustum hysteresis, hard max lifetime). Ragdoll despawn removes
  its physics bodies/joints and skinned NPC state; persistent map entities
  (world brushes, static props, stations, pickups, breakable-brush state) are
  never despawned. Headless callers without a camera fall back to timer-only
  cleanup (`InteractWorld::step` / `step_with_view(..., None)`).
- Map transitions load the destination asynchronously behind a windowed
  loading overlay (map name, phase, animated progress bar); paths without a
  renderer use the synchronous loader and keep the deterministic fade.
  Audio and viewmodels are wired separately.

## Public APIs / hooks

- `engine_interact`:
  - `InteractWorld::{new, step, step_with_view, drain_events, resolve_pickup, spawn_pickup,
    wake_all_props, apply_impulse, push_prop_in_front, raycast_target,
    apply_target_damage, target_center, targets_in_radius, summary,
    dump_lines, broken_brush_models, broken_brush_model_indices,
    take_pending_brush_breaks}`; `PlayerContact`, `Vitals`, `InteractEvent`,
    `InteractSummary`.
  - `apply_pickup(PickupKind, &mut CombatState) -> Option<PickupOutcome>`,
    `LootSpec`, `StationKind`, `ammo_crate_profile`.
  - `resolve_landmark_spawn(&EntitySystem, landmark, hull, collision) ->
    Option<TransitionSpawn>`, `required_models(&EntitySystem)`.
  - Target IDs: `interact_target_id(TargetCategory, index)` /
    `decode_interact_target(TargetId)` using `TARGET_TAG = 0x4000_0000`
    (category 0 = prop, 1 = breakable brush).
- `engine_combat`: `CombatState::{export_carry, apply_carry}` and
  `CombatCarry` (owned/clips/ammo/active/last/health/armor/alive/god).
- App: `AppCombat::{export_carry, apply_carry, apply_pickup, heal_player,
  give_player_armor, give_ammo}`; `gameplay::Gameplay::{interact,
  interact_mut, set_use_held, set_combat_vitals, take_player_push,
  take_changelevel_request, drain_app_interact_events}`; `interact::
  InteractRuntime`, `GameplayTargets`, `TransitionFade`,
  `App::{begin_changelevel, advance_transition, perform_changelevel,
  process_interact_events, update_combat_with_targets,
  sync_interact_vitals, interact_push_prop}`.

## Proposed updates for existing docs (not applied here)

- README controls: add `E` (hold: chargers/ammo crates) and `G` (push prop);
  note pickups are automatic on touch/proximity; F4 includes interactables.
- FEATURE_GAP / ROADMAP: move physics props, pickups/health/battery/ammo,
  suit/health chargers, breakable crates/barricades (runtime brush
  collision/visual removal) and `trigger_changelevel` transitions to
  implemented; remaining gaps: prop-prop physics, weapon pickups beyond
  the four catalog weapons, ammo pools beyond four, station output logic,
  audio.
