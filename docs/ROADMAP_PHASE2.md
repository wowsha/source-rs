# Phase 2 — From map viewer to playable HL2

**Status:** draft v0.1
**Owner:** orchestrator
**Last updated:** 2026-12-13
**Scope:** Milestones P0–P8 that turn the finished viewer (Phase 1) into something
playable. Planning only; no code.

---

## 1. What "playable" means — pick a target

These are very different projects. The plan supports both, but the order matters.

| Target | Definition | Effort ballpark |
|---|---|---|
| **A. Sandbox** | Spawn any HL2 map, walk, shoot, use the gravity gun, throw physics props, fight a handful of NPC classes. No campaign logic, no map transitions. | ~60–70 agent-days |
| **B. Campaign** | Play `d1_trainstation_01` → `d3_citadel_05` with HL2's actual map logic, scripts, NPCs, weapons, vehicles, transitions, and ending. | ~120–160 agent-days |

**Recommendation:** ship **A** first as P0–P5, then decide on **B** (P6–P8) with real data
in hand. A sandbox proves every subsystem; the campaign is then mostly content logic and
volume of NPC/weapon classes.

---

## 2. What already exists (don't rebuild it)

- BSP/VPK/VTF/VMT/MDL readers, lightmaps, terrain + brush + prop collision.
- Walker with Source movement constants, sky/fog/water/overlays, golden harness.
- Static props, brush entities at spawn pose, detail sprites, leaf ambient sampling (M7b).

## 3. What Source has that we don't

| Capability | Source mechanism | Our starting point |
|---|---|---|
| Entity runtime | `CBaseEntity`, class registry, think/schedule, I/O (`FireOutput`), save/restore | nothing — props are static scene data |
| Physics | VPhysics (Havok), prop collision, constraints, ragdolls, vehicles | brush/terrain collision + Rapier decision (D12) |
| Animation | `CStudioHdr` sequences, layers, flexes, IK, events, attachments | LOD0 static meshes only |
| NPC AI | `CAI_BaseNPC`, schedules/tasks/conditions, navigation mesh, senses, squads | nothing |
| Combat | weapons, damage types, traces, prediction, viewmodel | nothing |
| Audio | spatial voices, DSP, soundscapes, music, dialogue | nothing |
| UI | VGUI2, HUD, menus, save/load screens | egui dev overlay only |
| Scripting | entity I/O graphs + HL2 C++ game logic (public SDK 2013) | nothing |
| Effects | particles, decals, sprites, beams, gibs | detail sprites + overlays only |

**Big advantage:** HL2's game logic is in the **public Source SDK 2013** (`game/server/hl2`,
`game/shared`). We can read it as a specification and reimplement behaviors — movement,
weapons, NPC schedules — the same way we used `gamemovement.cpp` for the walker. It is a
spec, not a library: no SDK code goes in the repo.

---

## 4. Milestones

Effort is sequential plan units (reality compresses with parallel agents; see Phase 1 note).

### P0 — Entity runtime + I/O (10)
- Class registry, `EntityId`, think scheduling, keyvalue spawn, `targetname`/`target` resolution.
- Inputs/outputs (`FireOutput`), delays, `StartDisabled`, `parentname`.
- `logic_relay`, `logic_timer`, `logic_auto`, `math_counter`; door/button examples.
- Cvar/console integration; entity dump command.
- **Exit:** a map's doors/buttons/relays work from a scripted test harness; no NPCs yet.

### P1 — Physics (12)
- Rapier world behind `engine-physics`; static colliders from BSP/props.
- `prop_physics`, `prop_physics_multiplayer`, constraints (`phys_lengthconstraint`,
  `phys_spring`), simple ragdolls, `phys_impact` sounds deferred.
- Player push/standing on dynamic props; grab/throw primitives (no gravity gun visuals).
- **Exit:** throw a crate, stack crates, walk on them; deterministic tests.

### P2 — Animation runtime (15)
- MDL sequences, blend layers, bone masks, events (`AE_*`), attachments, flexes,
  root motion, sequence transitions, `$sequence` lookups.
- Studio model LOD/skin already partially there; add bone matrices + GPU skinning.
- **Exit:** `prop_dynamic` plays idle/attack animations; NPC placeholders animate.

### P3 — Weapons + combat + HUD (12)
- Viewmodel rendering (separate FOV/depth), weapon base, pistol/SMG/shotgun/crowbar,
  hitscan + projectiles, damage/health/armor, death/ragdoll hookup, crosshair/HUD.
- **Exit:** shoot a physics prop and a placeholder NPC; health/ammo HUD.

### P4 — NPC core + first classes (20)
- **Navigation: parse the shipped `.ain` node graphs** (`maps/graphs/<map>.ain`, 78 files in
  `hl2_pak_dir.vpk`, every campaign map) and run A* over `CAI_Network`-style nodes/links.
  HL2's NPCs do **not** use `CNavMesh`/`.nav` — no `.nav` files ship and no HL2 NPC
  references navmesh. This removes the "generate navmesh from BSP" risk entirely.
- Senses (see/hear), schedules/tasks/conditions, enemy memory, squads, speech hooks.
- Classes: `npc_zombie`, `npc_combine_s` (basic), `npc_headcrab`, `npc_antlion`.
- **Exit:** zombies chase and attack; combine shoot from cover points (simplified).

### P5 — Vehicles + gravity gun (10)

> **Vehicle slice landed 2026-12-20 (`wave-vehicles-w10`):** `engine-vehicle` + app bridge: `prop_vehicle_jeep`/`prop_vehicle_airboat` spawn, deterministic land/slope/water physics with sweeps, airboat buoyancy/thrust, jeep boost, health/damage, enter/exit, chase camera, shipped MDL rendering, HUD/F2/F4, soundscript events (`docs/VEHICLES.md`). Map-template airboat spawning/relocation landed in `wave-template-spawn` (`docs/TEMPLATES.md`). Still deferred: vehicle-vs-dynamic prop/NPC collision, wheel/suspension animation, APC/crane/other vehicle classes.
- `prop_vehicle_jeep`/airboat physics, enter/exit, camera, damage.
- Gravity gun: pick up/hold/launch props, NPC interaction.
- **Exit:** drive the buggy on coast; gravity-gun a barrel into a zombie.

### P6 — Map logic + scripting (12)
- Trigger volumes (`trigger_multiple`, `trigger_once`), `func_door`, `func_breakable`,
  `env_*` logic, `point_template`, `logic_case`, chapter transitions.
- Port HL2's C++ map logic as reimplemented Rust behaviors, driven by entity keys.
- **Exit:** the trainstation intro sequence plays; doors/openings behave.

### P7 — Audio + UI (10)

> **Audio slice landed 2026-12-16 (`wave-audio`):** `engine-audio` + app audio director: cpal/symphonia playback with null fallback, WAV/MP3/OGG decode, deterministic 3D mixer, HL2 soundscript/soundscape parsing, combat/impact/NPC/door/ambient/pickup/G-Man events, console `volume`/`snd_mute`/`snd_restart`/`play`/`voice`/`gman`, `--no-audio`. UI/menu/console/HUD basics landed separately.
>
> **Audio depth landed 2026-12-20 (`wave-audio-deep2`):** deterministic soundscape `playrandom` one-shots (seedable scheduler) and positional layers (`env_soundscape` `position0..3` target origins, `position random`, `soundlevel`/`soundmixer`/`suppress_on_restore` parsing) while keeping the 2D bed/crossfade/DSP path; talker/response-rule parser + runtime (`response_rules.txt` and includes/nags/terminal_pa) and `sentences.txt` parser; speaker `AddContext`/`RemoveContext`/`ClearContext`/`DispatchResponse` inputs; citizen `$gender01`/`$gender` placeholder expansion (`male01`/`female01`) and response variation; music/ambient fade-in restart and map music-script resolution; optional per-voice spatial occlusion (low-pass + volume) via `PlayRequest`/`SoundEvent::occlusion` + `set_voice_occlusion`. Still deferred: multi-word synthesized sentence concatenation, `.vcd` scene cue playback from talker rules, talker `applycontext`/delay/`respeakdelay` timing and multi-track music crossfades, world occlusion queries in the app loop, subtitles/captions.
- Spatial sound, voice lines, music, DSP-lite (reverb zones), soundscapes.
- VGUI-like menu/HUD, save/load UI, map browser, options.
- **Exit:** playable with sound and menus; save/restore mid-map.

### P8 — Campaign integration + polish (15)
- All HL2 maps, NPC/weapon roster, vehicles, endings, chapter flow.
- Performance pass (NPC counts, physics), packaging, mod hooks.
- **Exit:** campaign completable start to finish.

---

## 5. Cross-cutting rules

- **Sandbox before campaign.** Every subsystem must be provable in isolation.
- **SDK 2013 is the spec.** Reimplement behaviors in Rust; never vendor or paste SDK code.
- **No Valve assets in the repo**, including scripts/sound/UI skins; read from `HL2_DIR`.
- **Physics:** Rapier behind a trait (D12); Jolt stays the fallback. Player movement stays
  BSP-clipnode/terrain based, not Rapier, to preserve HL2 feel.
- **Animation and AI are the two schedule risks.** Both get explicit spike milestones
  before their full milestones.

## 6. Risks

| Risk | Impact | Mitigation |
|---|---|---|
| NPC AI scope (schedules, squads, speech) balloons | H | Timebox to 4 classes; port schedules from SDK, not invent |
| Animation runtime (blend layers, IK, events) | H | Spike MDL sequence playback early (P2 start) |
| HL2 campaign logic is C++-only | M | SDK 2013 is public; reimplement per entity, test per map |
| Physics/vehicle parity vs Havok feel | M | Rapier tuning + documented divergences; feel over exactness |
| Voice/audio licensing | M | User-owned content only; no shipped audio |
| Save/restore complexity (entity state) | M | Snapshot trait per entity; start with position/health/ammo |
| Performance with 20+ NPCs + physics | M | Budgets at P4; spatial partitioning for AI/physics |

## 7. Immediate next spikes (before P0)

1. **MDL sequence playback** — can we animate one prop end-to-end? (1 day)
2. **Rapier integration** — static world + one dynamic crate, player collides (1 day)
3. **`.ain` navigation** — parse one shipped graph and path between two nodes (1 day)
4. **Entity I/O harness** — spawn a `logic_relay`/door and drive it from a test (1 day)

## 8. Decision needed from the human

1. **Target A or B** (sandbox vs campaign) — changes P4–P8 drastically.
2. **Physics engine confirmation** — Rapier, or spike Jolt first?
3. **Audio ambition** — "sounds right" vs "HL2-accurate DSP/voice timing".
4. **UI** — VGUI-like retained UI (D13) before or after weapons/HUD?
5. **Mod support** — do we want custom BSPs/scripts to work, or HL2 content only?
