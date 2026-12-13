# Phase 2 — AI & Animation Runtime (playable HL2 sandbox)

**Status:** draft v0.1
**Owner:** AI/anim planning agent
**Last updated:** 2026-12-13
**Scope:** Design for ROADMAP_PHASE2 milestones **P2** (animation runtime) and **P4** (NPC core).
Planning only — no code. Companion docs: `ROADMAP_PHASE2.md`, `PLAYER.md`, `CRATE_MAP.md`, `RISKS.md`.
References (read-only spec only, never copied): `ref/source-sdk-2013` (Valve Source SDK 2013 SP game code),
`ref/noclip` (MIT, cross-check only). Shipped-data checks below were run against the local install at
`D:\SteamLibrary\steamapps\common\Half-Life 2` on 2026-12-13.

Confidence tags: `[SDK]` = read in SDK 2013 source; `[LOCAL]` = verified in the shipped install;
`[VERIFY]` = plausible but not yet measured — a spike (§6) must settle it before coding depends on it.

---

## 0. Decisions up front

| # | Decision | One-line reason |
|---|---|---|
| D-A1 | **Parse shipped `.ain` node graphs; do not build `.nav`/CNavMesh support and do not generate nav from BSP in v1.** | HL2 ships 78 `.ain` files and zero `.nav` files `[LOCAL]` (§2.1). HL2 NPC code uses the node graph, never CNavMesh `[SDK]` (§2.2). |
| D-A2 | **Schedules are Rust const tables, not a runtime DSL parser.** | Same model as SDK (data + interpreter `[SDK]`), compile-checked IDs, no parser to debug (§1.4). |
| D-A3 | **One new `engine-ai` crate + one new `engine-anim` crate; `asset-mdl` grows studio tables; `asset-ain` is a small new L1 parser crate.** | Follows CRATE_MAP layering: L1 parsers know no AI/GPU; CPU anim/AI stay headless-testable (§1.6, §3.6). |
| D-A4 | **CPU bone evaluation + GPU skinning via storage buffer.** No GPU bone setup in v1. | ≤20 NPCs × ~60 bones is trivial CPU work; GPU compute bone setup is unjustified complexity (§3.5). |
| D-A5 | **Cut for v1: squads, speech/response rules, hint/tactical goals, IK chains, flexes, scripted scenes, dynamic graph rebuild.** | §7. Each is a subsystem unto itself; none gates the zombie slice (§4.3). |

Headline risks (detail §6): compressed-animation decode (§3.2), schedule-runtime wedging (§1.3),
local steering vs. root motion (§1.5/§3.3). The earliest end-to-end slice is **one zombie** (§4.3).

---

## 1. AI architecture

### 1.1 Layer stack (what Source does, conceptually)

`CAI_BaseNPC` is a composition of components created by factory virtuals (`CreateSenses`,
`CreateNavigator`, `CreateMotor`, `CreatePathfinder`, … `[SDK]` ai_basenpc.h). Per think, the
pipeline is: **sense → gather conditions → select/maintain schedule → run tasks (+movement) →
advance animation → move**. Our Rust equivalent keeps the same order but as plain structs owned
by one `Npc` aggregate (component vtables become fields; per-class overrides become trait methods
or match arms on a class enum — see §1.6).

| Layer | Source owner | Responsibility | v1 Rust home |
|---|---|---|---|
| Senses | `CAI_Senses` `[SDK]` ai_senses.h | Sight list (cone + LOS), heard-sound list, per-entity last-seen times | `engine-ai::senses` |
| Memory | `CAI_Enemies` / `AI_EnemyInfo_t` `[SDK]` ai_memory.h | Per-enemy LKP, last/first-seen times, reaction delay, eluded/danger flags | `engine-ai::memory` |
| Conditions | `GatherConditions()` + per-class overrides `[SDK]` | Bitset of facts (see enemy, can melee, took damage, heard…) | `engine-ai::conditions` |
| Schedule selection | `SelectSchedule()` → `TranslateSchedule()` `[SDK]` | Decision tree: state + conditions + failed-schedule history → schedule ID | `engine-ai::schedule` (per-class fns, §1.4) |
| Tasks | `StartTask()`/`RunTask()` `[SDK]` | Sequential imperative steps; each can complete, fail, or run forever | `engine-ai::tasks` |
| Movement | `CAI_Navigator` + `CAI_Motor` + `CAI_LocalNavigator` `[SDK]` | Path request, waypoint following, yaw/speed control, local avoidance | `engine-ai::motor` (§1.5) |
| Animation | `CBaseAnimating` + `HandleAnimEvent` `[SDK]` | Activity→sequence, cycle, layers, events (§3) | `engine-anim` (§3) |
| Squads | `CAI_SquadManager` `[SDK]` ai_squad.h | Member lists, per-enemy strategy slots, shared enemy memory, leader | **cut v1** (§1.7) |
| Speech | `CAI_Expresser` + response system `[SDK]` ai_speech.h | Concept→response rules, scenes, lip-sync | **cut v1** (§1.7) |

NPC states (`NPC_STATE_*`: idle/alert/combat/script/playdead/prone/dead `[SDK]` ai_npcstate.h) are
mostly *derived* from schedule+conditions in Source; v1 keeps an explicit `NpcState` enum updated
by `SelectSchedule` for debugging, not as a separate machine.

### 1.2 The schedule/task/condition model

A **schedule** is `(name, ordered task list, interrupt-condition mask, fail-schedule default)`
`[SDK]` (ai_schedule.h `CAI_Schedule`, ai_task.h `Task_t {iTask, flTaskData}`). Runtime (`RunAI`
+ `MaintainSchedule` `[SDK]` ai_basenpc.h) semantics we must reproduce:

| Mechanism | Source behavior `[SDK]` | Rust v1 equivalent |
|---|---|---|
| Task lifecycle | `StartTask` once on entry, `RunTask` per think until status complete/fail; shared enum `TASKSTATUS_*` | `enum TaskStatus { Running, Complete, Failed(FailCode) }`; interpreter match on `TaskId` |
| Path tasks | Two-phase: `TASK_GET_PATH_TO_*` builds route, then `TASK_RUN_PATH`/`TASK_WALK_PATH` consumes it | Same two-phase split; path stored in `Npc::path: Vec<Waypoint>` |
| Fail chaining | `TASK_SET_FAIL_SCHEDULE SCHEDULE:X` — on task failure, jump to schedule X instead of dying | `ScheduleDef.fail: Option<ScheduleId>` + per-task override field; interpreter checks on `Failed` |
| Interrupts | Every think, if any condition in the *current schedule's* interrupt mask is set → abort schedule, re-run `SelectSchedule`. `COND_IDLE_INTERRUPT` lets idle schedules yield cheaply | `interrupt_mask: CondBits` per schedule; checked before `RunTask` each tick |
| `SelectSchedule` | Class decision tree over conditions/state/failure history (e.g. zombie: chase unless unreachable, then wander-angrily `[SDK]` npc_zombie.cpp) | Per-class `fn select_schedule(&NpcView) -> ScheduleId` — plain Rust match, unit-testable |
| `TranslateSchedule` | Post-selection remap (base→class-specific, e.g. zombie swaps combat-face→take-cover when enemy unreachable `[SDK]`) | `fn translate(class, sched) -> ScheduleId` per class |
| Overlays | Parallel mini-schedule that runs *with* base movement (move-and-shoot `[SDK]` ai_basenpc.h `CAI_MoveAndShootOverlay`) | Deferred to combine (P4e); model as `Option<OverlayState>` ticked alongside base schedule |
| Behaviors | Pluggable add-ons (lead, follow, assault, actbusy, fear…) `[SDK]` ai_behavior*.h attach to base NPC | **Cut v1** (§7); zombie/combine don't need them for the slice |

Conditions (`SCOND_t` `[SDK]` ai_condition.h): ~110 shared ids (see §1.1 table sources:
`COND_SEE_ENEMY`, `COND_CAN_MELEE_ATTACK1`, `COND_HEAR_DANGER`, `COND_LIGHT/HEAVY_DAMAGE`,
`COND_NEW_ENEMY`, `COND_LOST_ENEMY`, `COND_ENEMY_OCCLUDED`, `COND_TOO_CLOSE_TO_ATTACK`, …) plus
per-class extensions continuing from `LAST_SHARED_CONDITION`. Tasks similarly: hundreds shared
`[VERIFY exact count]` (`TASK_GET_PATH_TO_ENEMY_LKP`, `TASK_SET_ACTIVITY`, `TASK_MELEE_ATTACK1`, …)
plus per-class extensions from `LAST_SHARED_TASK`.

### 1.3 Enemy tracking (memory)

Per-enemy record (`AI_EnemyInfo_t` `[SDK]` ai_memory.h) — fields we keep verbatim in spirit:

| Field | Meaning | v1 use |
|---|---|---|
| `hEnemy` → `EntityId` | identity | yes |
| `vLastKnownLocation` / `vLastSeenLocation` | LKP (extrapolated) vs. last actually-seen point | both; chase tasks target LKP, LOS tasks target last-seen |
| `timeLastSeen`, `timeFirstSeen`, `timeLastReacquired`, `timeAtFirstHand` | reaction-delay and investigate logic | keep; discard-after timeout per class (SDK default discard `[VERIFY]`) |
| `timeValidEnemy` | earliest time enemy may be *selected* (reaction time) | keep — prevents instant perfect aim |
| `bDangerMemory`, `bEludedMe`, `bUnforgettable`, `bMobbedMe` | danger pos without enemy; whole squad lost track; never discard; mobbed flag | keep eluded + unforgettable; danger/mobbed deferred (feeds cover/flee schedules we cut) |
| `timeLastReceivedDamageFrom` | retaliation targeting | keep (damage → enemy memory update) |

Selection rule (Source): pick best enemy by disposition + validity + recency `[VERIFY exact scoring]`;
v1 simplifies to: valid (reaction-expired) enemy with newest `timeLastSeen`, tie-break nearest.
`SelectSchedule` then reacts to `COND_NEW_ENEMY` / `COND_ENEMY_DEAD` / `COND_LOST_ENEMY` edges —
our conditions module computes these edges from memory/senses each tick (level + edge bits).

### 1.4 Schedule DSL decision (the big one)

In C++ the schedules already *are* data: string blocks (`"Tasks" … "Interrupts" …`) parsed at
class load (`AI_DEFINE_SCHEDULE` macro + `LoadSchedulesFromBuffer` `[SDK]` ai_schedule.h,
ai_default.cpp). Example shape (behavioral reference — **we do not paste these strings**; we
author equivalent Rust tables):

```text
SCHED (conceptual sketch of Source semantics):
  tasks:      SET_FAIL_SCHEDULE(X), SET_ACTIVITY(idle), WAIT(5), WAIT_PVS
  interrupts: NEW_ENEMY, LIGHT_DAMAGE, HEAR_PLAYER, ...
```

| Option | Pros | Cons | Verdict |
|---|---|---|---|
| **A. Rust const tables** `static SCHEDULES: &[ScheduleDef]` with `TaskId`/`CondId` enums | Exhaustive `match` on tasks (compiler finds unhandled `TaskId`); zero parser; diffs cleanly; unit-testable headless | Adding a class = hand-writing tables (unavoidable either way); task *params* are `f32` — stringly `SCHEDULE:`/`ACTIVITY:` params (common in Source DSL `[SDK]`) become typed `ScheduleId`/`ActivityId` params | **CHOSEN** |
| B. Runtime text-DSL parser mimicking Source format | Fast to transcribe behavior; modders could author schedules | Parser + ID-space registry + error UX to build/debug; stringly params lose type safety; invites verbatim copying of Valve-authored DSL text (licensing smell, RISKS R-22) | Rejected for v1; revisit only if custom-content support becomes a goal (ROADMAP_PHASE2 Q5) |
| C. Code-only decision trees (no schedule tables; `SelectSchedule` directly drives a state machine) | No interpreter | Loses fail-chaining/interrupt semantics that zombie/combine schedules depend on; every class becomes bespoke spaghetti; untestable in isolation | Rejected |

`ScheduleDef` sketch (our design, §1.6): `{ id, tasks: &'static [(TaskId, TaskParam)], interrupts: CondBits, fail: Option<ScheduleId> }`
where `TaskParam` is a small tagged union (`Float(f32) | Schedule(ScheduleId) | Activity(ActivityId) | EnemyRange(f32)`),
covering the three param shapes Source DSL uses. Per-class ID spaces mirror Source's offset pattern
(shared ids first, class ids after) but as Rust enums with explicit discriminants — no runtime registry.

### 1.5 Senses, navigator, motor (detail)

**Senses** (`CAI_Senses` `[SDK]`): `Look(dist=2048 default)` gathers entities in radius, splits into
high-priority / NPC / misc lists with separate refresh timers `[VERIFY throttle constants]`;
`CanSeeEntity` = FOV cone + LOS trace (expensive, cached per gather); `Listen` consumes the global
sound list filtered by `GetSoundInterests()` bitmask + radius. v1 simplification: one seen-cache
(`HashMap<EntityId, SeenInfo{last_seen_tick, pos}>`), sight = cone(dot) + hull trace via
`engine-world` collision (same tracer the player uses, PLAYER.md §3), hearing = distance-attenuated
event list fed by combat/physics sounds (P3/P1 hooks; silent stub until then). Zombie is the
forgiving first target: poor sight, good hearing — slice still proves both paths.

**Navigator/pathfinder** (`CAI_Pathfinder` `[SDK]` ai_pathfinder.h): A* over the node graph
(`BuildRoute`, `BuildNodeRoute`) with link-usability filtering (hull fit, move-type acceptance,
stale-link checks) and local route finishing (triangulation/OBB-avoidance variants — v1: straight
segment to goal when within tolerance, else last-node→goal segment). Path output is a waypoint
list; `CAI_Navigator` tracks progress (`AINPP_*` states `[SDK]` ai_navigator.h).

**Motor/local movement** (`CAI_Motor`, `CAI_LocalNavigator` `[SDK]`): desired yaw/speed toward
current waypoint → turn-rate-limited yaw, accelerate along facing, step-up 18u / slope 0.7 ground
rules *identical to the player* (PLAYER.md §2/§3 — reuse `engine-player` stepping math, hull per
NPC class from `HULL_*` table `[SDK]` ai_hull.h: human/small-centred/wide-human/tiny/…).
Obstacle handling v1 = stop-and-wait (`COND_GIVE_WAY` edge) + slide; full local avoidance deferred.
Root-motion note: motor speed must match the playing locomotion sequence's ground speed or feet
slide; we scale `m_flPlaybackRate` (§3.3) to commanded speed after measuring sequence cycle length
`[VERIFY HL2's exact speed-matching: some classes bake speed into anims]`.

### 1.6 Rust module map

New crates (CRATE_MAP layering preserved: L1 parsers → L3 systems → app):

| Crate (new/extend) | Layer | Contents | Depends on |
|---|---|---|---|
| `asset-ain` *(new)* | L1 | `.ain` parser → `AiGraph { nodes: Vec<AiNode>, links: Vec<AiLink> }` (hull voffsets, node type/info/zone, per-hull link move-types) | `engine-core` |
| `asset-mdl` *(extend)* | L1 | Studio tables beyond meshes: bones, sequences, anims (raw spans), events, attachments, flex descs/controllers, IK chains/rules/locks, weightlists, pose params, bone controllers, hitboxes, bodygroups/skins | `engine-core` |
| `engine-anim` *(new)* | L3 | `StudioModel` (cached parsed MDL), `AnimState` per entity, bone evaluation, activity→sequence selection, transitions, AE extraction, attachment matrices | `engine-core`, `asset-mdl` |
| `engine-ai` *(new)* | L3 | `Npc` aggregate, senses, memory, conditions, schedule tables + interpreter, tasks, pathfinder (A*), motor; per-class modules (`zombie`, `combine`, `headcrab`, `antlion`, `metropolice`, `turret`) | `engine-core`, `engine-world` (collision/graph data via `engine-assets`), `engine-anim`, `asset-ain` |
| `engine-render` *(extend)* | L3 | Skinned draw path: bone-matrix storage buffer, `skinned` WGSL variant (§3.5) | existing |
| `app` *(extend)* | L4 | Owns `Vec<Npc>` + `Vec<AnimState>`; tick order: senses→conditions→schedules→motor→anim advance→render upload | all above |

`Npc` sketch (our fields, names generic):

```rust
pub struct Npc {
    pub id: EntityId, pub class: NpcClass,            // enum dispatch for Select/Translate/Start/Run
    pub state: NpcState,                               // idle/alert/combat/script/dead (debug)
    pub senses: Senses, pub memory: Enemies,           // §1.3
    pub conditions: CondBits, pub prev_conditions: CondBits,
    pub schedule: ScheduleRuntime,                     // current id, task idx, task status, fail override
    pub enemy: Option<EntityId>, pub target: Option<EntityId>,
    pub anim: AnimHandle,                              // activity requests into engine-anim
    pub health: f32, pub weapons: WeaponState,        // P3-owned; AI reads ammo/attack-ready bits
    pub path: PathState, pub motor: MotorState,       // §1.5
}
```

`CondBits = [u64; 4]` (256 conditions max `[VERIFY shared+class ceiling]`; Source uses 256 exactly,
`MAX_CONDITIONS 32*8` `[SDK]` ai_condition.h — we mirror capacity, not layout).

Per-class dispatch: match on `NpcClass` to `zombie::select_schedule(&npc)`, etc. No trait objects,
no vtables — exhaustive match keeps P4 honest (adding a class = adding match arms + tables).

### 1.7 Squads & speech (described, then cut)

**Squads** `[SDK]` ai_squad.h: named groups (created via `squadname` keyvalue), ≤16 members,
per-enemy strategy-slot allocation (e.g. only N combine suppress from cover), shared enemy memory
updates, leader election, sound arbitration (`FOkToMakeSound`). Combine aggression/cover behavior
leans on slots heavily; without squads our combine (P4e) is solo-only — acceptable for sandbox,
documented divergence.

**Speech/response** `[SDK]` ai_speech.h, AI_ResponseSystem.h: `CAI_Expresser::Speak(concept)` →
rule-scored response choice from scenes/scripts, with speaking states, lip flexes, and
`COND_TALKER_RESPOND_TO_QUESTION` interplay. This is content + audio aligned (P7 territory).
V1: `SpeechSink` trait with no-op impl; NPCs may still *emit* concepts (debug log) so P7 can fill in.

---

## 2. Navigation

### 2.1 Evidence from the shipped install `[LOCAL]` (checked 2026-12-13)

Local HL2 at `D:\SteamLibrary\steamapps\common\Half-Life 2` (today's reference machine):

| Check | Method | Result |
|---|---|---|
| Loose `*.nav` in `hl2/maps/` | directory listing | **0 files** (80 loose `*.bsp` present) |
| Loose `*.nav` anywhere under HL2 tree | recursive search | **0 files** |
| `maps/graphs/` loose `.ain` | directory listing | directory exists, **empty** |
| `.nav` entries in VPKs | parsed all 5 `hl2/*_dir.vpk` directory trees (correct v2 entry layout) | **0 `nav` entries in every pack** |
| `.ain` entries in VPKs | same parse | **78 `ain` entries in `hl2_pak_dir.vpk`** under `maps/graphs/<map>.ain`: `intro`, `d1_trainstation_01..06`, `d1_town_*`, `d1_eli_*`, `d1_canals_*`, `d2_coast_*`, `d2_prison_*`, `d3_c17_*`, `d3_citadel_*`, `credits`, `background01–07` |
| BSP-embedded nav? | `d1_trainstation_01.bsp` VBSP v20 header + lump walk; byte search for `NAV` signature | no nav lump/signature; AIN is a separate filesystem file `[SDK]` loader path `maps/graphs/<mapname>.ain` (ai_networkmanager.cpp) |

### 2.2 What HL2 actually uses (and what CNavMesh is)

Two unrelated systems exist in the SDK 2013 tree; only one drives HL2 NPCs:

| | **AIN node graph** (HL2 SP) | **CNavMesh** (TF2/CS-generation) |
|---|---|---|
| Data | `maps/graphs/<map>.ain`, binary, version 37 `[SDK]` | `maps/<map>.nav` (+`.360.nav`), areas/connections/ladders/places `[SDK]` nav_file.cpp |
| Authoring | mapper-placed `info_node*` entities, compiled to `.ain` | auto-generated (`nav_generate`) + hand-edited areas |
| Runtime | `CAI_Network` + `CAI_Pathfinder` (A*) + `CAI_Navigator` `[SDK]` | `CNavMesh`/`CNavArea` — **zero references in `game/server/hl2/npc_*.cpp`** `[SDK]` grep 2026-12-13 |
| HL2 ships it? | **Yes — 78 files `[LOCAL]`** | No `[LOCAL]` |

**Recommendation (D-A1): implement the `.ain` parser + node-graph A*.** Do not parse `.nav`, do not
port CNavMesh area/pathfind semantics, and do not generate nav from BSP in v1. Rationale:
(1) shipped data exists for every campaign map; (2) HL2 NPC behavior (hints, hull voffsets, link
move-types, strider node adjustment in hl2_ai_network.cpp `[SDK]`) is defined against nodes, not areas;
(3) BSP-generation quality (door swings, displacement tops, prop blockers) is a research project that
still wouldn't match authored hint placement. Fallback for maps without `.ain` (custom/user maps):
NPCs idle in place with a console warning (documented cut, §7) — revisit with a node-scatter
generator only if mod-map support becomes a goal.

### 2.3 `.ain` format (binary loader `[SDK]` ai_networkmanager.cpp:475–715)

All little-endian via `CUtlBuffer` reads; version must equal `AINET_VERSION_NUMBER = 37` `[SDK]`;
mapversion mismatch tolerated for hl2/episodic game dirs `[SDK]` (we accept any mismatch with a
warning — our BSPs are the same shipped files).

| Section | Layout |
|---|---|
| Header | `i32 version`, `i32 mapversion`, `i32 numNodes` (≤ `MAX_NODES` `[VERIFY value]`) |
| Per node (`numNodes`×) | `f32 x, y, z, yaw`; `f32 vOffset[NUM_HULLS=11]` `[SDK]` ai_hull.h; `u8 nodeType` (+3B pad on X360 only); `u16 nodeInfo`; `i16 zone` |
| Links header | `i32 totalLinks` |
| Per link (`totalLinks`×) | `i16 src`, `i16 dest`, `u8 acceptedMoveTypes[NUM_HULLS]` — per-hull `Navigation_t` (`NAV_GROUND/JUMP/FLY/CLIMB/…` `[SDK]` ai_navtype.h `[VERIFY full enum]`) |
| WC table | `i32 editorId[numNodes]` (Hammer node ids; edit-mode only — parse-and-ignore) |

Notes: the old *text* format (with neighbor/visible/connected bitstrings) is `#if 0`'d in the SDK
loader `[SDK]` ai_networkmanager.cpp:724ff — shipped files are binary. Visibility bitstrings are
runtime-derived; our A* needs only nodes+links. Node `zone` partitions opportunistic pathfind
shortcuts in Source `[VERIFY]` — v1 ignores zones (A* over full graph; graphs are ≤ few thousand
nodes `[VERIFY max per map]`).

### 2.4 Pathfinding & local navigation plan

| Piece | v1 design |
|---|---|
| Nearest node | brute-force scan by distance² with hull-fit check (`CanFitAtNode` equivalent: link-graph + trace probe `[VERIFY Source test]`) — graphs small enough |
| A* | binary-heap open list, g = link length, h = euclidean; reject links whose `acceptedMoveTypes[hull]` excludes required nav type; goal tolerance stops early (`TASK_SET_TOLERANCE_DISTANCE` equivalent) |
| Route finish | last waypoint → goal point direct segment (mirrors Source local-route finish `[SDK]` ai_pathfinder.h) |
| Waypoint following | motor seeks `waypoint.pos + hullVOffset`, advances within `tolerance` (Source default 24–64u `[VERIFY]`), yaw-rate limited |
| Blocked/stuck | timeout → `FAIL_NO_ROUTE_BLOCKED` equivalent → fail schedule (this is what makes zombie `SCHED_ZOMBIE_CHARGE_ENEMY` fallback fire `[SDK]` npc_zombie.cpp) |
| Dynamic links | doors/dynamic-link entities can disable links at runtime `[SDK]` ai_dynamiclink — **deferred**; v1 treats all links static (zombie door-bash schedule cut with it) |
| Ladders | `NAV_CLIMB` links parsed but motor ignores climb in v1 (player laddering also deferred, PLAYER.md §3) |

### 2.5 NavMesh contrast (for the record — not built)

`CNavArea` = convex quad (4 corners + implicit corner heights), directional connections to
neighbours, attribute flags (crouch/jump/…), hiding spots, ladder endpoints `[SDK]` nav_area.h/nav_file.cpp;
pathfind = area-graph A* with `CNavPath` smoothing. None of this exists in HL2 content `[LOCAL]`,
so porting it buys nothing for HL2 maps. If a future target adds TF2 maps, revisit as `asset-nav`
parser — explicitly out of scope here.

---

## 3. Animation runtime

### 3.1 Files & header tables

An animated model = `.mdl` (studio header + tables) + `.vvd` (vertices, bone weights, vertex-anim
deltas, materials) + `.vtx` (LOD mesh routing) + `.phy` (collision/ragdoll — P1/P3, ignored here).
`asset-mdl` today parses meshes only and *validates-but-ignores* bone/skin tables `[LOCAL]` lib.rs
("No bone transforms are applied… shipped static props carry a single identity root bone").
P2 extends it to decode (offsets are relative-pointer `int` fields, classic Source studio layout):

| Table (studiohdr_t / seqdesc) | Contents P2 must decode | Source ref |
|---|---|---|
| Bones | name, parent, bonecontroller refs, pos/quat bind pose, position/quaternion scale, flags (flex-bearing etc.) | `mstudiobone_t` `[SDK]` studio.h |
| Sequences | label, **activity + actweight**, BB, **blend grid** (`groupsize[2]`, `animindex`, 2 pose-param axes), **weightlist** (per-bone mask), **autolayers**, **IK rules + IK locks**, events table, fade-time, entry/exit nodes, pose keys, activity modifiers | `mstudioseqdesc_t` `[SDK]` (read in full) |
| Animations | per-(bone,frame-block) compressed streams; flags `RAWPOS/RAWROT/ANIMPOS/ANIMROT/DELTA/RAWROT2` + interp procedures (axis/quat/aimatbone/aimatattach/jiggle) | `mstudioanimdesc_t` `[SDK]` |
| Events | type (`AE_*` + options string), cycle position | `mstudioevent_t` `[SDK]` |
| Attachments | parent bone, local pos/quat offset | `mstudioattachment_t` `[SDK]` |
| Flexes | desc (FACS name), controllers (min/max, remap type), rules, controller-UI | `mstudioflex*` `[SDK]` — **decode tables, eval deferred** (§3.4) |
| IK | chains (bone lists, types), per-seq rules, locks (foot pinning) | `mstudioik*` — **decode tables, solve deferred** except locks-as-data (§3.4) |
| Bone controllers | bone, axis, min/max — procedural yaw/pitch adjustment (aim) | `mstudiobonecontroller_t` `[SDK]` via CStudioHdr |
| Pose parameters | name, range, loop — driven by blending (body yaw/pitch lean) | `mstudioposeparamdesc_t` `[SDK]` |
| Hitboxes/bodygroups/skins | damage volumes, mesh-group switches, skin families | needed for combat (P3) + correct zombie variants |

### 3.2 Bone evaluation pipeline (CPU, per entity per tick)

Source flow (`CBoneSetup` `[SDK]` public/bone_setup.h, `animation.cpp`): 
**init bind pose → accumulate each active layer's pose (weighted, bone-masked) → apply global pose
parameters → apply bone controllers/adjustments → build bone-to-world**. Sequence sampling decodes
compressed anim streams at `cycle × fps`, handling delta anims (relative to previous pose —
root-motion carriers).

| Stage | Detail | v1 scope |
|---|---|---|
| Sequence decode | Uncompress Vector48/Quat48/64 + value-pointer streams; axis-interp & quat-interp procedures; delta anims | **Full — this is the hard core (§3.6 H1)** |
| Blend grid | 2D blend over pose params via sequence `groupsize` grid + pose keys | Full (locomotion direction blends need it) |
| Layers | Base sequence at weight 1; **autolayers** additive on top (e.g. aim/gesture upper body while base walks); **weightlist mask** zeroes masked bones per layer | Full — combine aim depends on it |
| Bone controllers | yaw/pitch adjustments on spine/head bones from aim targets | Full (cheap; replaces aim-IK for v1) |
| IK chains/locks | foot IK during gait, aim IK, IK locks pinning feet | **Deferred** — decode tables; solve only if a class visibly needs it (strider legs = deferred class anyway) |
| Flexes | controller weights → vertex deltas (VVD vertanims) | **Deferred** — weights fixed 0 in v1 |
| Hitbox/attachment update | world matrices for hitboxes + attachments | Full (muzzle/headcrab) |

### 3.3 Sequence control (what AI drives)

| API (Source) | Semantics `[SDK]` animation.h/.cpp | Rust `engine-anim` |
|---|---|---|
| `LookupSequence(label)` / `LookupActivity(label)` | string→index; activities map via activity list (game-defined `ACT_*` ids `[SDK]` ai_activity.h) | `StudioModel::sequence_by_name`, `activity_by_name` (string→`ActivityId` newtype over shared table) |
| `SelectWeightedSequence(activity, cur)` | weighted-random pick by `actweight`, avoiding current when alternatives exist `[VERIFY exact exclusion rule]` | `select_weighted(rng, activity, cur)` |
| Cycle advance | `cycle += playbackRate × dt × fps`; loops or clamps; `m_flPlaybackRate` scales (locomotion speed-match, hit-stop) | `AnimState::{cycle, rate, seq}` advanced in sim tick |
| Transitions | entry/exit node graph + `GotoSequence`/`FindTransitionSequence` picks intermediate seqs to avoid pops; per-seq fade in/out times shape crossfade | v1: crossfade by fade times only, **skip node-graph search** (accept pops on gait changes; measure in spike S-A2) |
| Root motion | `GetSequenceLinearMotion` returns per-cycle delta (pos+yaw); blended-move classes apply it; most NPCs ignore (motor moves body) | Expose delta query; locomotion uses rate-scaling instead; scripted `prop_dynamic` may opt-in |
| `GetAnimationEvent(a,b)` | events whose cycle ∈ [a,b] this step → `HandleAnimEvent` (sounds, melee timing, weapon fire) | `drain_events(state) -> impl Iterator<AnimEvent>` crossing cycle (incl. loop wrap) |
| Attachments | bone-relative matrix → muzzle, held weapon, headcrab-on-head | `attachment_matrix(i) -> Mat4` |

**How HL2 NPCs drive it:** tasks call `TASK_SET_ACTIVITY ACT_x` (or play-sequence tasks) →
entity picks weighted sequence for activity, advances cycle at `playbackRate`; movement tasks
(`TASK_WALK_PATH`/`TASK_RUN_PATH`) set locomotion activities; `TASK_MELEE_ATTACK1` plays the melee
sequence and completes on its event/end `[SDK]` npc_BaseZombie.cpp schedules. Aim layers come from
autolayer rules in the sequence data itself (aim pitch/yaw pose params driven by bone controllers),
not from AI math. Our tasks mirror this: `Task::SetActivity`, `Task::PlaySequence`,
`Task::MeleeAttack1` (wait-for-event variant), `Task::FaceEnemy/FaceIdeal` (yaw via motor).

### 3.4 Events, attachments, flexes, IK — disposition

| Feature | v1 | Notes |
|---|---|---|
| `AE_*` events | **Build** | Zombie melee damage timing, combine fire bursts, headcrab leap all hang off events/tasks. Zombie melee: task waits for sequence end + applies damage in range check `[VERIFY per-class timing]` — either way needs event plumbing |
| Attachments | **Build** | Combine muzzle (tracer origin), zombie headcrab spawn point, weapon viewmodel anchoring (P3) |
| Flexes | Decode, don't eval | Citizens' faces unreadable without them — accepted v1 loss; controllers stay 0.0 |
| IK chains (foot/aim) | Decode, don't solve | Foot sliding on slopes accepted; strider (leg-IK showcase) deferred class (§5) |
| IK locks (data) | Decode | Harmless to carry; foot-pin eval deferred with chains |
| Bone controllers | **Build** | Cheap yaw/pitch; the v1 aim solution for combine |
| Pose params/blend grids | **Build** | Directional locomotion + aim blends |
| Jiggle/aimat procedures | Decode-fail-soft | Treat unsupported interp procedures as identity deltas + `tracing::warn` `[VERIFY which shipped anims use them]` |

### 3.5 GPU skinning plan (consistent with current renderer)

Current state `[LOCAL]`: `engine-render` draws static chunks/props only — `asset-mdl` notes
identity-root-bone assumption; zero skinning code in render crate or WGSL (`textured.wgsl`,
`water.wgsl`, `sky.wgsl`, `shader.wgsl` only). Plan:

| Element | Design |
|---|---|
| Vertex data | VVD → interleaved vertex buffer: pos, normal, uv, **bone indices (u8×4) + weights (f32×4)**; max influences = stored count `[VERIFY: Source VVD carries 3 weighted bones + implicit 4th? — `mstudioboneweight_t` `[SDK]`; spike S-A1 must confirm before buffer layout freezes]` |
| Bone matrices | One `wgpu` storage buffer of `mat4`, uploaded per frame: `record_offset` per skinned draw (dynamic offset or per-draw bind-group slice). CPU `engine-anim` owns `Vec<Mat4>` per entity (world-space, includes entity transform) |
| Shader | New `skinned_generic.wgsl` family (per CRATE_MAP §3.2 provenance header): `world = Σ wᵢ·B[idxᵢ]·pos`, normal via upper-3×3 sum + normalize; reuse existing material/lightmap sampling for the surface (NPCs are vertex-lit in Source — use unlit/vertex-light path `[VERIFY HL2 NPC lighting model: mostly fixed-function lambert + envmap]`; no lightmaps) |
| Flex deltas | Deferred: second vertex stream (vertanim deltas × flex-weight uniform array) — v1 weights = 0, stream omitted |
| LODs | v1: LOD0 only (VTX routing parsed, sub-LOD selection deferred); bodygroup/skin switching via existing material registry |
| Sorting | Skinned opaque draws in main opaque pass; no shadow pass exists in renderer (none required by P2 exit) |
| Determinism/goldens | Bone matrices derive from sim-tick cycles → golden poses reproducible (pose JSON gains `anim_cycle` field) |

Per-frame cost ceiling: CPU eval ≤ ~20 NPCs × 128 bones × few layers + one buffer upload — noise
vs. chunk meshing. If NPC counts grow (sandbox spawning), budget guard: cap simultaneous skinned
entities / LOD-drop eval rate `[VERIFY target counts at P4 gate]`.

### 3.6 Rust types sketch (`engine-anim`, `asset-mdl` extensions)

```rust
// asset-mdl additions (plain decoded data, no eval):
pub struct StudioTables { bones: Vec<Bone>, sequences: Vec<SeqDesc>, anims: Vec<AnimDescRaw>,
  events: Vec<StudioEvent>, attachments: Vec<Attachment>, flexes: FlexTables,
  ik_chains: Vec<IkChain>, weightlists: Vec<WeightList>, pose_params: Vec<PoseParam>,
  bone_controllers: Vec<BoneController>, hitboxes: HitboxSets }
// engine-anim:
pub struct StudioModel { tables: StudioTables, meshes: Vec<ModelMesh>, /* activity->seq index */ }
pub struct AnimState { model: Arc<StudioModel>, base: LayerState, layers: Vec<LayerState>,
  pose_params: Vec<f32>, controllers: Vec<f32>, playback_rate: f32, cycle: f32 }
pub struct LayerState { seq: u32, cycle: f32, weight: f32, fade: f32 } // fade = remaining crossfade
pub enum AnimEvent { kind: u32, options: String, attach: Option<u32> } // AE_* type + payload
```

**Genuinely hard (flagged):**
- **H1 — Compressed anim decode.** Five stream flavors + two interp procedures + delta anims +
  per-bone remapping (`RemapAnimBone` `[SDK]`). Errors are silent pose corruption, not crashes.
  Mitigation: spike S-A1 decodes a known walk cycle and diffs extrema/bbox vs. seq BB (§6).
- **H2 — Layer/mask/blend interaction.** Weightlist masks × autolayer additivity × 2D blend grids ×
  pose-key interpolation × crossfade-on-transition. Wrong order = T-pose limbs or double-transformed
  aim. Mitigation: golden frames of (idle, walk+aim, melee) before P4 builds on top.
- **H3 — Root-motion vs. motor speed.** Sequences authored at fixed ground speeds; motor commands
  vary. Rate-scaling fixes average speed but not per-class phase (Source tunes per class `[VERIFY]`).
  Mitigation: zombie spike measures slide; per-class `speed_scale` table.

---

## 4. Milestone refinement (P2 and P4 splits)

ROADMAP_PHASE2 sizes P2=15, P4=20 (sequential plan units). Split below; each sub-milestone has an
acceptance demo runnable in the sandbox viewer. Order is dependency-forced: P2a→b→c before any NPC
looks right; P4a can start in parallel with P2c once paths debug-draw.

### 4.1 P2 — Animation runtime (15) → P2a–P2e

| Sub | Scope | Acceptance demo |
|---|---|---|
| **P2a** Studio tables | `asset-mdl` decodes bones/seqs/anims/events/attachments/weightlists/pose-params/controllers; `xtask anim-info <mdl>` dumps activities+sequences | `xtask anim-info` on zombie/combine/headcrab MDLs lists ACT_IDLE/ACT_RUN/melee seqs with weights > 0; corrupt offsets → typed errors only |
| **P2b** Bone eval | Compressed decode (H1), pose accumulate, blend grids, weightlist masks; CPU `bone_matrices()` | Headless test: zombie idle seq at cycle 0.5 produces finite matrices, bone0=root, bbox within seq BB; no panics on 3 shipped models |
| **P2c** GPU skinning | Vertex bone streams, storage buffer, `skinned_generic.wgsl`, entity transform join | `prop_dynamic` zombie plays idle textured in `d1_trainstation_01`; golden pose matches CPU-reference silhouette (diff < tol) |
| **P2d** Layers/transitions | Autolayers, crossfade (fade times), playback rate, weighted activity selection, pose params + bone controllers | Combine-style demo model: walk base + aim autolayer tracks a moving target bone; gait switch A→B crossfades without 1-frame identity pose |
| **P2e** Events/attachments/root-motion | AE drain (loop-wrap safe), attachment matrices, `GetSequenceLinearMotion` equivalent, `HandleAnimEvent` routing into AI tasks | Debug overlay prints AE firings with cycles over one melee loop; muzzle attachment matrix tracks aim bone |

Deferred past P2 (post-sandbox candidates): flex eval, IK chain solving, transition node-graph
search, sub-LODs. Each is additive on P2a tables (already decoded).

### 4.2 P4 — NPC core (20) → P4a–P4e

| Sub | Scope | Acceptance demo |
|---|---|---|
| **P4a** Nav data + A* | `asset-ain` parser; `AiGraph`; A* pathfinder; path debug-draw (console `ai_draw_paths`) | On `d1_town_01`: path from spawn to a teleported player renders, waypoints ordered, length sane; missing `.ain` map warns + disables NPC navigation |
| **P4b** Senses+memory+conditions | Sight (cone+trace), hearing stub list, `Enemies` memory, condition edges (new/lost/dead/damage) | Debug overlay: zombie `COND_SEE_ENEMY` lights when player crosses cone at 30u, clears behind wall; LKP marker shows last-seen point after player breaks LOS |
| **P4c** Schedule runtime + motor | Schedule tables/interpreter (§1.4), fail-chaining, interrupts, motor (step/slope via player math), idle/wander for zombie | Zombie stands idle, wanders node-to-node (no player): `TASK_WALK_PATH` completes, no wedge in 60 s soak |
| **P4d** Combat slice | Chase + melee + flinch/die (die *anim* first; ragdoll needs P1 — hook when ready) | **Vertical slice (§4.3)**: zombie sees player, chases via node graph, melee-attacks (player HP drops / console damage), dies and falls |
| **P4e** Second wave | Combine soldier (ranged: establish-LOS, burst fire from P3 weapons, aim autolayer, no squads/cover goals v1) + headcrab (leap attack) [+ antlion ground-chase only if time] | Combine fires tracers/hitscan from cover-less stance and advances to LOS; headcrab hops/leaps at player; both die cleanly |

### 4.3 Earliest end-to-end vertical slice (minimum set)

**One zombie that sees, chases, attacks, dies.** No other class, no squads/speech/cover/hints.

| System | Minimum needed | Explicitly *not* needed |
|---|---|---|
| Spawn | `npc_zombie` keyvalue spawn via P0 entity runtime; origin/yaw from map entity | templates, dynamic spawning mid-map |
| Collision | `engine-world` hull trace + step (exists); ground snap | Rapier bodies for NPCs (P1 props only) |
| Nav | `.ain` parse + nearest-node + A* + waypoint tolerance (§2.4) | dynamic links, hints, zones |
| Senses | cone+LOS sight vs player only; hearing = gunshot events optional (stub: none) | sound-interest bitmask fidelity, smell |
| Memory | single-enemy record (LKP, last-seen, reaction delay) | multi-enemy scoring, danger memory |
| Schedules | 4 tables: idle-stand (shared), `SCHED_ZOMBIE_CHASE_ENEMY` (`GET_CHASE_PATH→RUN_PATH→FACE_ENEMY` `[SDK]`), `SCHED_ZOMBIE_MELEE_ATTACK1` (`FACE→ANNOUNCE→MELEE→POST_WAIT` `[SDK]`), fail→idle | release-headcrab, door-bash, ambush, swat-item schedules (cut; headcrab-on-zombie is P4e+) |
| Tasks (≈10) | set-activity, set-fail-schedule, set-tolerance, get-chase-path, run/walk-path, wait-for-movement, face-enemy, melee-attack1, announce-attack (noop), stop-moving, wait/wait-PVS | get-path-to-cover/flank/hintnode families |
| Conditions (≈12) | see-enemy, new-enemy, lost-enemy, have-los, can-melee1, too-close-to-attack, enemy-dead, enemy-unreachable, task-failed, light/heavy-damage, idle-interrupt | hear-*, smell, weapon-blocked family |
| Animation | ACT_IDLE/WALK(or RUN)/MELEE via P2b–P2e; playback-rate speed match (H3) | layers/autolayers (zombie barely aims), flexes, IK |
| Damage/death | player HP (P3 minimal: melee tick damage + console), zombie HP, flinch anim, die anim | ragdoll (P1 hook later), gibs, headcrab release |

Zombie schedule shapes above are taken from `npc_BaseZombie.cpp` behavior `[SDK]` (chase: set-fail →
tolerance 24 → get-chase-path(600) → run-path → face-enemy; melee: stop → face → announce →
melee → post-wait). We author equivalent Rust tables (§1.4), we do not copy the DSL text.

---

## 5. Parity table — the 8 classes that matter

Effort key: S ≈ ≤2d, M ≈ 3–5d, L ≈ 6–10d, XL >10d (after P2+P4a–d platform exists; platform cost excluded).
"Hull" = `HULL_*` `[SDK]` ai_hull.h. All ground classes reuse §1.5 motor unless noted.

| Class (SDK file) | Movement | Attack / weapon | Senses & special | Needs beyond platform | Effort |
|---|---|---|---|---|---|
| **Zombie** `npc_zombie.cpp`, `npc_BaseZombie.*`, fast/poison variants | Ground, node graph; lurch gait (fast = run anims) | Melee claws (range-gated); poison variant spits later | Weak sight, strong hearing; swat props; **releases headcrab on death-anim** `[SDK]` | Headcrab spawn-on-death (P4e); poison spit (P3 projectile) deferred | **S** (slice already; variants = params) |
| **Headcrab** `npc_headcrab.cpp/.h` (normal/fast/poison) | Hop/leap ballistic + ground scuttle; burrow/canister states | Leap-bite (fast variant faster arcs) | Short sight/smell; burrow-in ambush; ceiling-crawl variant | Leap trajectory tuning; burrow anims; poison = P3 spit + damage-over-time | **M** |
| **Combine soldier** `npc_combine.cpp/.h`, `npc_combines.*` (soldier/officer/prison-guard) | Ground + **move-and-shoot overlay**; take-cover/hide-reload in Source | SMG1/AR2 bursts (P3 weapons); scoped aim autolayer | Full sight (2048) + hearing; squad suppression slots (cut v1) | Weapon plumbing, aim controllers, burst logic; cover = LOS-path goal only v1 | **L** |
| **Antlion** `npc_antlion.cpp/.h` (+ guard/worker) | Fast ground scuttle; burrow/unburrow travel; flip-recover; guard = large hull charge | Bite/melee; guard charge | **Pheromone** (bugbait) attraction; thumper flee `[SDK]` sound interests | Burrow states, pheromone entity, flip anim; guard needs charge steering | **L** (ground-chase-only = M) |
| **Metrocop** `npc_metropolice.cpp/.h` | Ground; manhack deploy (separate flyer entity) | Stun baton melee + 9mm pistol; arrest/warn behaviors | Sound-investigate heavy; deploy-manhack (`SCHED_METROPOLICE_DEPLOY_MANHACK` `[SDK]`) | Arrest/warn schedules, baton anims, manhack flyer-lite (deferred → metrocop = baton chase v1) | **M–L** |
| **Turret** (floor/ground/ceiling) `npc_turret_floor.*`, `npc_turret_ground.cpp` | **Stationary** (deploy animation); scanning yaw/pitch | Hitscan bursts when target in cone | Scan-cone sight only; no navigation at all | Deploy/retract anims, scan pattern; cheapest class — do early for P3 proof | **S** |
| **Strider** `npc_strider.cpp/.h` | Scripted-boss ground; custom navigator; **6 leg IK targets** `[SDK]` header | Minigun + warp-ball projectile | Tall LOS; node-position adjustment helper `[SDK]` hl2_ai_network.cpp | Leg IK solving, bone followers, custom motor — **defer past sandbox** | **XL** |
| **Gunship** `npc_combinegunship.cpp` (`CBaseHelicopter`) | **Flyer** — off-graph steering, no nodes | Burst cannon + sticks | Aerial LOS; no ground pathing | Flyer navigator/motor (whole second movement stack) — **defer past sandbox** | **XL** |

Sandbox order: zombie → turret (P3 proof) → headcrab → combine → metrocop(baton) → antlion-lite →
[post-sandbox: antlion full, strider, gunship]. Poison/fast variants ride along as data once bases land.

---

## 6. Risks & 1-day spikes (top 5)

| # | Risk (L×I) | Early signal | 1-day spike that de-risks it | Pass bar |
|---|---|---|---|---|
| R-A1 | **Compressed anim decode wrong** (H×H) — silent pose corruption; blocks all NPC visuals | Bones explode/stretch in P2b first frame | **S-A1:** decode zombie walk anim streams only; assert per-frame bone0..n within seq BB extrapolated ±tolerance; print min/max joint speeds | 100% frames finite, BB respected, no procedure fallback warnings > 5% bones `[VERIFY thresholds at run]` |
| R-A2 | **Schedule runtime wedges NPCs** (H×H) — fail-chaining/interrupt subtleties loop forever (biggest schedule risk, §1.2) | Zombie stuck in one schedule > 30 s in P4c soak | **S-A2:** headless zombie interpreter with scripted fake conditions (see→chase→melee→target-dead→idle), 600 s sim, assert schedule visits ⊆ expected set, no same-task > 10 s | Zero wedges; transitions logged match hand-derived expectation |
| R-A3 | **AIN parse/A* mismatch** (M×H) — wrong node/link semantics → paths through walls | P4a debug paths clip geometry | **S-A3:** parse `d1_town_01.ain` + 2 more maps; route 20 random node pairs; trace-check each waypoint segment LOS/step feasibility | ≥95% segments feasible `[VERIFY bar]`; parse counts match header ints |
| R-A4 | **Skinning upload/perf divergence** (M×M) — CPU/GPU matrix mismatch or upload churn at 20 NPCs | Smeared/skewed models; frame spikes | **S-A4:** one zombie mid-walk: render + read back 100 GPU-transformed verts vs CPU reference | Max vertex error < 0.1u; 20-NPC stress < 2 ms CPU eval+upload `[VERIFY hardware]` |
| R-A5 | **Motor/root-motion slide & stuck** (H×M) — feet skate, NPCs grind on doors/props | Visible skating; stuck counter trips on flat | **S-A5:** zombie follows 200u flat path: commanded vs. anim ground-speed error; door/prop obstacle course stuck count | Mean slide < 10% speed `[VERIFY]`; 0 permanent stucks (fail-schedule recovers) |

Cross-reference: ROADMAP_PHASE2 §7 already schedules spikes #1 (MDL playback) and #3 (nav) —
S-A1/S-A4 = spike #1 split in two, S-A3 = spike #3 resolved by §2.1 evidence (parse `.ain`, done
analytically; S-A3 is the coding confirmation).

---

## 7. What NOT to build (explicit v1 cuts)

| Cut | Why it stays cut | Revisit trigger |
|---|---|---|
| Squads & strategy slots (§1.7) | Own subsystem (slots, shared memory, leader, sound arbitration); combine works solo at reduced fidelity | Multi-combine tactics demanded post-sandbox |
| Speech / response rules / scenes (§1.7) | Content-authored rule sets + audio lip-sync (P7) entanglement | P7 audio milestone |
| Hint nodes, tactical services (cover/flank/squad goals) | Path-goal families (`PATH_COVER`/`PATH_FLANK` `[SDK]` ai_schedule.h) + hint graph data; Source combine leans on them but LOS-goal approximation suffices v1 | Combine "feels dumb" in playtest |
| Dynamic links / graph rebuild / edit mode | Runtime graph mutation + hammer-id tables `[SDK]`; shipped maps don't need it | Doors physically blocking NPC routes in tests |
| `.nav` / CNavMesh / BSP nav generation | No shipped HL2 data (§2.1); wrong model for HL2 NPCs | TF2-map target (separate milestone) |
| IK chains (foot/aim/hand) | Solvers + locks + autoplay interactions; strider is the only showcase class and it's deferred | Strider/gunship enter scope |
| Flex evaluation | Vertex-delta plumbing + controller authoring; faces only | Citizen/dialogue milestone (with speech) |
| Scripted sequences / choreography (cine) | Separate scene system (`TASK_SCRIPT_*`, `CSceneEntity`) — campaign tech, not sandbox | Campaign target B chosen |
| Behavior framework (lead/follow/assault/actbusy/fear) `[SDK]` ai_behavior* | Pluggable behaviors multiply schedule interactions (R-A2) | Companion-NPC campaigns (Alyx) |
| NPC ladder climbing, jumping-link traversal beyond flat hops | Motor extensions; player ladders also deferred (PLAYER.md §3) | Maps routing NPCs vertically |
| Flyer navigation (gunship/scanner/manhack full) | Second movement stack (3D steering, no graph) | Gunship class enters scope |
| NPC save/restore of AI state | Snapshot trait per component; v1 persists hp/pos/class only | Save/load feature (P7) |
| Weapon pickup/inventory AI for NPCs | Equipment system; sandbox spawns armed classes directly | Looting demanded by users |

---

## Appendix — evidence index (paths read 2026-12-13)

| Claim | Source |
|---|---|
| Schedule/task/condition structures, DSL macros, interrupt masks | `src/game/server/ai_schedule.h`, `ai_task.h`, `ai_condition.h`, `ai_default.cpp`, `hl2/npc_BaseZombie.cpp` |
| Component factories, `SelectSchedule`/`TranslateSchedule`, overlays | `src/game/server/ai_basenpc.h` |
| Senses API + defaults (2048 look dist) | `src/game/server/ai_senses.h` |
| Enemy memory fields | `src/game/server/ai_memory.h` |
| Navigator/pathfinder A* surface | `src/game/server/ai_navigator.h`, `ai_pathfinder.h` |
| Squad/speech surfaces | `src/game/server/ai_squad.h`, `ai_speech.h`, `AI_ResponseSystem.h` |
| NPC states, hulls, nav types | `ai_npcstate.h`, `ai_hull.h`, `ai_navtype.h` |
| `.ain` binary layout, version 37, loader path | `ai_networkmanager.cpp` (lines 475–715) |
| Shipped `.ain` count / zero `.nav` | local install VPK directory parse + filesystem checks (§2.1) |
| Studio tables (seqdesc fields, anim flags, flex/IK structs) | `src/public/studio.h`, `src/game/shared/animation.h/.cpp`, `src/public/bone_setup.h` |
| Activity ids | `src/game/shared/ai_activity.h` |
| Class shapes (zombie/combine/antlion/metro/headcrab/turret/strider/gunship) | `src/game/server/hl2/npc_*.{h,cpp}` headers + schedule defines |
| Current renderer/mdl state (no skinning) | `crates/asset-mdl/src/lib.rs`, `crates/engine-render/` listing + shader scan `[LOCAL]` |
