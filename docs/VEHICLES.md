# Vehicles (Jeep / Airboat)

Headless deterministic surface-vehicle simulation plus app bridge for
`prop_vehicle_jeep` and `prop_vehicle_airboat` map entities (Phase 2 P5).
The simulation lives in the `engine-vehicle` crate; model loading, HUD,
camera, input, dynamic prop/NPC collision routing, audio events and player
seat state live in `crates/app/src/vehicle.rs`. Integration hooks are
additive: a small external-instance/model registration path in `gameplay.rs`,
a persistent HUD prompt line plus vehicle health/boost meters in `engine-ui`,
and routing in `main.rs`.

## Map entities

| Class | Model | Behaviour |
| --- | --- | --- |
| `prop_vehicle_jeep` | `models/buggy.mdl` (fallback default) | Drivable jeep: land physics, steering, foot brake, handbrake, rechargeable boost meter, health/damage. |
| `prop_vehicle_airboat` | `models/airboat.mdl` (fallback default) | Amphibious airboat: land physics plus buoyancy, water drag, water thrust and steering on water surfaces triangulated from the map's water scene chunks. |

Parsed keys: `origin` (feet/model origin at hull bottom-centre), `angles`
(`yaw` used; pitch/roll are not preserved on spawn), `model`,
`vehiclescript`, `health` (overrides max health), `VehicleLocked`
(non-zero locks the seat), `targetname`. `prop_vehicle_jeep` entries using a
non-jeep model/script (`models/combine_apc.mdl` / `apc_*.txt`, used by
Combine APCs in shipped maps, or crane models) are skipped; `prop_vehicle_crane`
and `prop_vehicle_apc` are out of scope.

Shipped maps use `prop_vehicle_airboat` named
`global_newgame_spawner_airboat`; the entity is spawned at its authored map
origin. Maps where that fixture sits inside water (for example
`d1_canals_07`) float and drive normally. On maps where the authored fixture
is inside a sealed spawner/template room or outside the water mesh (for
example `d1_canals_06`), the vehicle remains at that authored origin; map
logic that would relocate/re-spawn the airboat is not implemented yet.
`VehicleSystem::adopt_new_entities` can add vehicles from newly materialized
`prop_vehicle_*` entities without disturbing existing state (returns the new
indices), so a future template-spawn hook only needs to adopt entities and
append their models to the shared palette.

## Controls

- **Proximity prompt / enter / exit**: walk (or drive) within range of a
  vehicle; the HUD shows `Press E to drive ...` (or `Press E to exit ...`)
  and **`E`** enters/exits. `E` only intercepts when a vehicle is in range or
  the player is driving, so hold-`E` stations and other interactables keep
  working everywhere else. Driving clears held inputs and lowers the gravity
  gun.
- **`W` / `S`**: throttle / brake then reverse (Source airboat/jeep style).
- **`A` / `D`**: steer left / right (steering yaw rate scales with speed and
  reverses when backing up).
- **`Space`**: brake + handbrake (strong deceleration, reduced lateral grip).
- **`Shift`**: jeep boost (accelerates faster and raises top speed while the
  boost meter drains; meter recharges when not boosting). Ignored by the
  airboat.
- **Mouse**: orbit the third-person chase camera while driving (click to
  grab the pointer first as in walk mode).
- **`F2`**: logs `[vehicle] ...` status (counts, active vehicle speed,
  health, boost, water state, dynamic prop/NPC/breakable impact counters).
  **`F4`**: dumps every vehicle line (including tilt/heave and dynamic hit
  totals) plus the app bridge state. **`F3`** force-exits the vehicle before
  switching walk/fly.
- **HUD**: while driving, the bottom-centre HUD shows a vehicle health meter
  (and a jeep boost meter); the weapon line shows the vehicle name and speed.
  The persistent prompt shows enter/exit text when in range.
- Weapons, gravity gun input, reload, weapon switching and viewmodel are
  suppressed while driving. Exiting searches for a clear, dry, standable
  position beside the vehicle (left/right candidates with a downward footing
  probe), then concentric rings around the vehicle to find a nearby bank/solid
  ground when over water or air. If boxed in, the exact pre-entry pose is
  restored when that pose is still safe; otherwise over open water/air with
  no safe footing the driver stays seated and a `no safe place to exit`
  notice is queued. A destroyed vehicle force-ejects the player (falling back
  to any clear lifted candidate, the pre-entry pose, or the hull top). The
  player controller is moved with the driven vehicle every fixed 120 Hz step
  so triggers, AI and physics proxies continue to see the player.

## Simulation model

Hammer units, Z-up, Source yaw degrees (positive turns left/CCW), gravity
600 u/s². `Vehicle::position` is the feet/model origin; the collision hull is
`position + config.hull.mins .. position + config.hull.maxs` (axis-aligned,
roughly 104x68x58 for the jeep and 120x72x52 for the airboat). Fixed dt is
clamped to 50 ms; zero/non-finite dt is a no-op and NaN inputs sanitize to
zero. No RNG or wall-clock state is used, so a scripted input replay is
bit-identical.

| Parameter (approx.) | Jeep | Airboat land | Airboat water |
| --- | ---: | ---: | ---: |
| Max forward speed (u/s) | 900 (1170 boosted) | 520 | 760 |
| Max reverse speed (u/s) | 300 | 260 | 260 |
| Acceleration (u/s²) | 520 (988 boosted) | 360 | 700 |
| Turn rate cap (deg/s) | 95 | 85 | 85 |
| Health | 750 | 500 | 500 |
| Effective mass | 900 | 650 | 650 |

- **Ground**: a hull downward probe gets the contact normal; velocity is
  constrained to the ground tangent plane, throttle/brake forces act along
  the slope, gravity's tangential component pulls downhill, lateral grip
  damps sideways slip, and a post-move down probe snaps to slopes. Movement
  uses swept `CollisionWorld` hull traces with slide/clip iterations against
  brushes, displacement terrain, `.phy` hulls and prop triangles. A terrain
  heightfield safety net catches displacement cliff-edge holes.
- **Airboat water**: the app builds a `WaterField` from all
  `SurfaceKind::Water` scene chunks (triangulated, XY grid accelerated).
  Water depth drives a buoyancy spring with vertical damping around a 14 u
  draft; horizontal water thrust/drag/lateral drag replace land forces while
  in water. Entering/leaving water emits events (splash/stop sounds).
- **Static collision response**: velocity is clipped against each contact
  plane (inelastic, no bounce), crease/head-on hits stop, wall impacts above
  90 u/s emit `Impact` events and impacts above 300 u/s deal damage
  (`(speed - 300) * 0.12`).
- **Dynamic collisions**: the host implements `DynamicObstacleQuery`
  (`PhysicsVehicleObstacles` in the app bridge) to expose every live
  physics prop body as its existing Rapier AABB/velocity/mass and every live
  NPC as its hull AABB/velocity. Each step the vehicle hull is swept against
  expanded obstacle AABBs, so thin props and NPCs cannot be tunneled through
  at high speed or large dt. Impacts exchange inelastic momentum using the
  vehicle/obstacle masses: light props barely slow the vehicle, heavy props
  damp it strongly, and NPCs cost a smaller human-mass fraction. Prop hits
  stop the vehicle at the contact plane for that step and emit
  `DynamicImpact { obstacle, speed, position, normal, impulse }`; the app
  applies the impulse at the contact point to the existing Rapier body
  (`PhysicsRuntime::apply_vehicle_prop_hit`, waking dormant props and never
  creating duplicate bodies) and routes speed-scaled damage to breakable
  props through the normal interact target-damage path. NPC hits plow
  through with momentum loss, call `NpcWorld::damage_npc` with vehicle-scaled
  damage, shove living survivors along a collision-clipped knockback delta,
  and rely on the normal `Died` event -> ragdoll spawn path; a 0.5 s
  per-NPC cooldown suppresses duplicate hits. Dynamic impacts above 350 u/s
  deal small mass-ratio vehicle damage and emit the normal `Damaged` /
  `Destroyed` events.
- **Destruction**: `apply_damage` or reaching zero health marks the vehicle
  destroyed (immobile, dark tint); a driven vehicle force-ejects the player
  safely. The app's `Destroyed` event plays the impact sound, notifies the
  HUD, and routes a radial blast (radius 280 u, damage 90) through the shared
  gameplay explosion path: physics impulses for props/ragdolls, radial NPC
  damage, and player damage with distance falloff.
- **Visual suspension / hover**: deterministic spring-damper pitch, roll and
  heave respond to longitudinal/lateral acceleration, braking, steering and
  landing transitions (jeep) or gentle hover bob/tilt on water (airboat).
  `Vehicle::render_transform` applies the local pitch/roll and heave offset on
  top of the logical ground-aligned orientation; collision, player sync and
  chase camera use the logical transform. `wheel_spin_deg` accumulates
  forward-speed wheel rotation diagnostics.
- **Boost**: jeep only; requires throttle, no brake/handbrake, meter above
  0.15; drains at 0.5/s, recharges at 0.22/s, emits start/stop events.

These constants are feel-based, not a Havok/`vehicle_*.txt` script
reimplementation; see the tuning table in `VehicleConfig::for_kind`.

## Rendering and audio

- Models load from the content DB through the existing dynamic-model path
  (`models/buggy.mdl`, `models/airboat.mdl` with their VVD/VTX and VMT/VTF
  materials). Without content a coloured hull-box placeholder is used. Model
  geometry is appended to the shared gameplay dynamic palette once per map
  load; each fixed frame the app appends one instance per vehicle using the
  live transform (yaw + ground-normal alignment + suspension/hover
  pitch/roll/heave), so vehicles render through the existing dynamic model
  pass.
- Vehicle sound events use the existing `AudioSystem` public
  `play_sound_event` API (no changes to `audio.rs`): `ATV_engine_start/stop`,
  `ATV_turbo_on/off`, `ATV_impact_heavy/medium`, `Airboat_engine_start/stop`,
  `Airboat_impact_hard/soft/splash`, `Airboat_water_stopped`; dynamic
  prop/NPC impacts reuse the same impact sound events.

## Tests

- `crates/engine-vehicle/tests/vehicle.rs`: synthetic flat acceleration,
  cruise, reverse, steering, foot brake vs handbrake, boost/recharge, sloped
  ramp terrain following + normal alignment, static obstacle collision/impact
  damage, dynamic prop collision impulse/damping (light vs heavy mass),
  NPC plow-through with hit cooldown, high-speed thin-prop no-tunneling swept
  test, deterministic dynamic replay, jeep suspension pitch/roll/render
  transform tilt, airboat hover bob/tilt/heave, dynamic impact
  destruction events, entity adoption, airboat buoyancy equilibrium + water vs
  land speed + water entry/exit events, NaN/zero-dt safety, entity parsing
  (including skipping APC `prop_vehicle_jeep`), enter/exit state errors and
  locked/destroyed seats.
- `crates/app/src/vehicle.rs` tests: synthetic placeholder-model spawn,
  prompt/enter/drive/exit with player sync and collision-free exit, boxed-in
  exit fallback, vehicle pushing a prop through its existing physics body
  (no duplicate bodies), breakable prop shattering at speed through the
  interact event path, lethal and non-lethal NPC hits with death impulse /
  ragdoll spawn events, refusal to exit into open water or air, forced
  destroyed-vehicle exit, dry-bank ring search exit, destroyed-vehicle
  ejection events; HL2_DIR-gated probes on `d2_coast_01` (real `buggy.mdl`
  model, enter, drive, suspension tilt in render transform, exit, load_map
  dynamic-frame instance, vehicle explosion into physics/NPC damage) and
  `d1_canals_07` (real `airboat.mdl`, water field from scene water chunks,
  float, hover bob/tilt, enter, drive, safe non-submerged exit).
- `crates/engine-ui/src/hud.rs` tests cover vehicle meter clamping/clearing
  and meter HUD drawing.

## Limitations

- Extra vehicle classes are still out of scope: `prop_vehicle_apc`/crane
  remain unsupported and `prop_vehicle_jeep` entries using APC/crane
  models/scripts are skipped. No passenger seats, mounted guns or crane hook;
  map entity outputs (`PlayerOn`/`PlayerOff`, `OnTrigger`) are not fired by
  entering/driving.
- Rigid single-hull model: the hull stays axis-aligned (yaw does not change
  the footprint); suspension pitch/roll/heave and airboat hover bob are
  visual model offsets only (no per-wheel body dynamics, wheel/track
  animation or skinned vehicle animation; `wheel_spin_deg` is diagnostic).
- Dynamic obstacle collision uses each prop/NPC's AABB and the existing
  prop/NPC bodies (no new vehicle rigid body or prop duplication); NPC
  collisions are plow-through with damage/knock/ragdoll events rather than
  continuous rigid-body contact.
- Some canal maps author the airboat spawner fixture inside a sealed template
  room/out of water; without map-template relocation logic such vehicles stay
  at their authored origin and may not be reachable or floating. The engine
  exposes `VehicleSystem::adopt_new_entities` for a future template-spawn
  integration, but template code is not modified.
- No swimming/underwater player handling, engine loop audio, gear shifts,
  damage smoke/fire particles, or first-person vehicle viewmodels.
- Driving uses a third-person chase camera; HUD shows a speed/vehicle label
  plus health/boost meters, while player combat health remains separate.
