# Vehicles (Jeep / Airboat Slice)

Headless deterministic surface-vehicle simulation plus app bridge for
`prop_vehicle_jeep` and `prop_vehicle_airboat` map entities (Phase 2 P5).
The simulation lives in the new `engine-vehicle` crate; model loading, HUD,
camera, input, audio events and player seat state live in
`crates/app/src/vehicle.rs`. Integration hooks are additive: a small
external-instance/model registration path in `gameplay.rs`, a persistent HUD
prompt line in `engine-ui`, and routing in `main.rs`.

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

Shipped canal maps use `prop_vehicle_airboat` named
`global_newgame_spawner_airboat` inside a `point_template`; canal maps that
continue the airboat route also carry a `logic_auto` `OnNewGame` output to
`global_newgame_entmaker` (`env_entity_maker`), which spawns and relocates
the template group to the maker pose. The app applies those template spawn
requests to the entity world, registers the spawned airboat with the vehicle
runtime, and replaces the latent source-entity fallback without duplicating
it. `d1_canals_05` keeps the fallback active until its trigger fires
`template_airboat,ForceSpawn`. Toxic-slime surfaces are included in the
airboat water field, and a template-spawned airboat whose hull is embedded
in brush geometry is relocated to the nearest clear water surface. See
`docs/TEMPLATES.md` for the full template lifecycle and limitations.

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
  health, boost, water state). **`F4`**: dumps every vehicle line plus the
  app bridge state. **`F3`** exits the vehicle before switching walk/fly.
- Weapons, gravity gun input, reload, weapon switching and viewmodel are
  suppressed while driving. Exiting places the player beside the vehicle at
  the first collision-free candidate (left/right, then lifted probes); if
  boxed in, the exact pre-entry pose is restored. The player controller is
  moved with the driven vehicle every fixed 120 Hz step so triggers, AI and
  physics proxies continue to see the player.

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
- **Collision response**: velocity is clipped against each contact plane
  (inelastic, no bounce), crease/head-on hits stop, wall impacts above
  90 u/s emit `Impact` events and impacts above 300 u/s deal damage
  (`(speed - 300) * 0.12`). `apply_damage` or reaching zero health marks the
  vehicle destroyed (immobile, dark tint); a driven vehicle ejects the
  player safely.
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
  live transform (yaw + ground-normal alignment), so vehicles render through
  the existing dynamic model pass.
- Vehicle sound events use the existing `AudioSystem` public
  `play_sound_event` API (no changes to `audio.rs`): `ATV_engine_start/stop`,
  `ATV_turbo_on/off`, `ATV_impact_heavy/medium`, `Airboat_engine_start/stop`,
  `Airboat_impact_hard/soft/splash`, `Airboat_water_stopped`.

## Tests

- `crates/engine-vehicle/tests/vehicle.rs`: synthetic flat acceleration,
  cruise, reverse, steering, foot brake vs handbrake, boost/recharge, sloped
  ramp terrain following + normal alignment, obstacle collision/impact
  damage, airboat buoyancy equilibrium + water vs land speed + water entry
  and exit events, deterministic bit-identical replay, NaN/zero-dt safety,
  entity parsing (including skipping APC `prop_vehicle_jeep`), enter/exit
  state errors and locked/destroyed seats.
- `crates/app/src/vehicle.rs` tests: synthetic placeholder-model spawn,
  prompt/enter/drive/exit with player sync and collision-free exit, boxed-in
  exit fallback, synthetic template airboat relocation/fallback replacement;
  HL2_DIR-gated probes on `d2_coast_01` (real `buggy.mdl` model, enter,
  drive, exit, load_map dynamic-frame instance), `d1_canals_07` (real
  `airboat.mdl`, water field from scene water chunks, float, enter, drive,
  exit, `env_entity_maker` relocation), `d1_canals_06` (global newgame
  template airboat spawn in playable water/float/drive) and `d1_canals_05`
  (trigger-triggered `point_template` ForceSpawn fallback replacement plus
  template NPC registration).

## Limitations

- Collision is against the static `CollisionWorld` only: vehicles do not
  push, damage or collide with dynamic physics props, NPCs or each other.
- Rigid single-hull model: no wheels/suspension/roll/pitch body dynamics, no
  wheel/track animation or skinned vehicle animation, no tilt from
  acceleration/braking; the hull is axis-aligned (yaw does not change the
  hull footprint).
- No passenger seats, mounted guns, crane hook, APC or helicopter vehicle
  classes; map entity outputs (`PlayerOn`/`PlayerOff`, `OnTrigger`) are not
  fired by entering/driving.
- No water-exit restrictions, drowning/underwater handling for the player,
  engine loop audio, gear shifts, damage smoke/fire or explosion effects.
- Map template spawning/relocation is textual/entity-based (see
  `docs/TEMPLATES.md`); `env_entity_maker` post-spawn direction/speed
  variance keys are not applied, and only airboat spawns get the
  embedded-hull nearest-water relocation fallback.
- Driving uses a third-person chase camera; first-person vehicle viewmodels
  and per-vehicle HUD art are not implemented (HUD shows speed label, health
  stays the player's combat HUD, boost/health appear in F2/F4 logs).
