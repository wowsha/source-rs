# HEV Suit, Auxiliary Power, Flashlight, Sprint & Underwater Breathing

This document records the HEV suit mechanics implemented for gameplay and their
HL2 tuning. The code lives in:

- `crates/engine-combat/src/suit.rs` — suit/aux state machine, constants, tests.
- `crates/engine-combat/src/state.rs` — `CombatState` integration, events,
  snapshot, `CombatCarry` persistence.
- `crates/engine-interact/src/pickups.rs` — `item_suit` pickup.
- `crates/engine-player/src/lib.rs` — `MoveInput::gate_for_suit` speed-tier
  gating helper.
- `crates/engine-ui/src/hud.rs` — separate ARMOR and AUX readouts/bars,
  flashlight/sprint/breather tags, underwater blue bands.
- `crates/engine-render/src/{lib.rs,scene_common.wgsl,textured.wgsl,shader.wgsl}`
  — uniform-only dynamic flashlight spot light.
- `crates/app/src/{main.rs,combat.rs,audio.rs,campaign.rs,interact.rs}` — input,
  fixed-step simulation wiring, debug logs, audio hooks and campaign/carry flow.

## Resource separation

`aux_power` is an independent `0..=100` resource owned by `SuitState`:

- It is **not** armor/battery and **not** health. Damage, healing and armor
  pickups never change aux; aux drain/recharge never changes health or armor.
- It only exists while the HEV suit is equipped. `item_suit` grants the suit
  and initialises aux to 100 while keeping the existing +100 armor/battery
  grant. Without the suit aux stays at 0, the flashlight is denied, sprint is
  blocked, and the HUD debug output hides aux/Suit state.
- Sandbox/default loadouts start suit-equipped with full aux. Campaign
  sessions starting at Chapter 1 (chapter index 0) reset the suit off; chapter
  starts at index >= 1 start suit-equipped with full aux. In-session
  `trigger_changelevel` maps preserve suit ownership, aux power and flashlight
  toggle through `CombatCarry`. (Campaign save files do not store suit state;
  resuming a Chapter 1 save restarts without the suit until it is picked up.)

## Aux constants / tuning (HL2 single-player)

| Consumer | Drain | Behaviour |
|---|---|---|
| Sprint (`Shift`) | `12.5 /s` (100 units in 8 s) | Edge-triggered on Shift press; requires suit and aux >= `10` (`SPRINT_MIN_AUX`). Drains only while actually moving horizontally (`moving` input). Release applies HL2's 0.1 s off-penalty (`1.25` aux). Holding Shift through depletion does not auto-restart until released and pressed again. |
| Flashlight (`F`) | `2.222 /s` (100 units in 45 s, base HL2) | Suit-only toggle. Turning on is denied at 0 aux. Automatically switches off when aux falls below `4.8` (`FLASHLIGHT_MIN_AUX`, just under one 5% notch) or when aux runs out. Turning off applies the 0.1 s penalty (`0.222` aux). |
| Underwater breather | `6.7 /s` (100 units in ~15 s) | Automatically active while the camera/player eye is inside an underwater leaf-water volume and the suit is equipped. At 0 aux the breather stays active while submerged (aux cannot recharge underwater), sprint and flashlight shut off, and a depletion cue fires once. Surfacing removes the breather (0.1 s penalty, `0.67` aux) and resumes recharge after the idle delay. |
| Recharge | `12.5 /s` (100 units in 8 s) | Only when all devices are off (including sprint held stationary) and `0.5 s` (`RECHARGE_DELAY_SECS`) has elapsed since the last device switched off. Caps at 100. |

Other tuning:

- Aux step `dt` is clamped to `0..=0.1 s`; zero/NaN dt is a no-op.
- Respawn keeps suit ownership, refills aux to 100 and switches devices off.
- Without the suit, movement uses the forced walk tier (`150 u/s`) and Shift is
  ignored (`MoveInput::gate_for_suit`). With the suit, an active sprint device
  selects `320 u/s`; otherwise normal (`190`) or Alt-walk (`150`).

## Flashlight rendering

The flashlight is a real dynamic spot light evaluated per fragment in the
forward scene shaders (`textured.wgsl` for world lightmapped walls and
vertex-lit static props, plus the flat fallback `shader.wgsl`). It is carried
in the camera uniform block (`Uniforms`, extended from 208 to 272 bytes with
four trailing `vec4` fields) so toggling it is uniform-only and never rebuilds
scene caches.

- Default range: `1200` Hammer units (~30 m); squared window
  `(1 - dist / range)^2`.
- Default colour: linear warm white `[1.0, 0.96, 0.86]`; intensity `3.0`.
- Cone: inner cosine `0.92` (~23° half-angle), outer cosine `0.72` (~44°),
  smoothstep penumbra, Lambert `N·L` against the shading normal.
- Disabled/off/not-suit/not-playing passes `None`, which writes an all-zero
  uniform (`intensity = 0`) and is an exact no-op.
- App wiring positions the spot at the walk camera eye and aims along the
  camera forward vector; it is suppressed in menus/pause/fly/vehicle/death.
- Limitation: dynamic/skinned model shaders and water do not yet sample the
  flashlight term; the static scene's walls and props do.

## Audio / HUD / debug cues

- `CombatEvent` additions `FlashlightToggled { on }`, `SprintStarted`,
  `SprintDenied`, `UnderwaterEntered`, `UnderwaterLeft`, `BreatherDepleted`
  map in `app/audio.rs` to shipped soundscripts (`HL2Player.FlashLightOn/Off`,
  `HL2Player.SprintStart`, `HL2Player.SprintNoPower`,
  `Player.AmbientUnderWater`, `Player.DrownStart`).
- HUD: health row unchanged; ARMOR readout/bar (blue) shown when suited or
  armor > 0; AUX readout/bar (amber) + `FLASHLIGHT`/`SPRINT`/`BREATHER` (or
  red `NO AUX`) tags only when suited; underwater blue bands frame the view.
- F2 `combat.log_line()` embeds `suit= aux= flashlight= sprinting= underwater=`;
  F2/F4 also print `AppCombat::suit_log_line()`. Changelevel logs include
  preserved suit/aux/flashlight.
