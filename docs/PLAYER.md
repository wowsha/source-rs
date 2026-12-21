# Player Controller, Camera, Input, and Runtime

Status: draft v0.1
Owner: player agent
Last updated: 2026-12-13
Scope: Phase 1 map viewer only - walk/duck/jump/swim/noclip a static HL2 BSP
       feels like HL2. No weapons, NPCs, props, vehicles, prediction, networking.
Companions: `docs/WORLD.md` (BSP clipnodes, trace/hull math - not re-derived here).
Authority order: shipped 20th Anniversary build > Source SDK 2013 SP source >
                 Valve Developer Community wiki > memory. See References.

Confidence tags used throughout: `[SDK]` = read in ValveSoftware/source-sdk-2013
SP branch source; `[LOCAL]` = read in the real install at
`$env:HL2_DIR`; `[RECALLED]` = from memory,
plausible but unverified; `[UNVERIFIED]` = explicitly not yet measured.
A wrong constant silently ruins feel, so untagged prose is design opinion,
and every number carries a tag.

## 0. Corrections to common assumptions (read first)

These contradict figures that circulate widely (and that a planner working
from memory would write down). Each is load-bearing for feel:

| Assumption | Truth | Source |
|---|---|---|
| Jump impulse 268.328, apex ~54 u | HL2 jump impulse 160 u/s, designed apex 21 u | `[SDK]` gamemovement.h `GAMEMOVEMENT_JUMP_HEIGHT 21.0`; CheckJumpButton `flMul = 160.0f` when gravity==600. 268.328 is `sqrt(2*800*45)` for 800-gravity games |
| Flat-ground speed 320 u/s | HL2 SP tiers: walk 150, normal 190, sprint 320. `sv_maxspeed 320` is only a ceiling | `[SDK]` hl2_player.cpp `hl2_walkspeed/hl2_normspeed/hl2_sprintspeed`; gamemovement CheckParameters takes `MIN(clientMaxSpeed, sv_maxspeed)` |
| Duck slows via a cvar | No cvar. Ground-ducked input is cropped to 1/3 in code; air-ducked is not cropped | `[SDK]` `HandleDuckingSpeedCrop()`, `frac = 0.33333333f` |
| Water uses sv_waterfriction 1 / sv_wateraccelerate 10 | SP WaterMove uses sv_friction (4) and sv_accelerate (10), caps wishspeed at 0.8x max. The sv_water* cvars exist but are not on this path | `[SDK]` WaterMove(); verify on shipped build, see §11 |
| fov_desired default is 90, or is 75 | Both, in different fields: shipped value is 90, engine compiled default ("def.") is 75 | `[RECALLED]` console echo `"fov_desired" = "90" ( def. "75" )`; wiki HL2 list says 90 |
| `sv_backspeed 0.6` slows backpedal in HL2 SP | Registered in movevars in all games; HL2 SP gamemovement does not apply it on the path read. Do not apply until measured | `[SDK]` movevars_shared.cpp registers it; SP gamemovement has no backspeed term `[UNVERIFIED]` |

## 1. Units and body

Source unit: 1 unit = 1 inch = 0.0254 m exactly (design intent; maps are
authored in inches). Speeds below are units/sec; m/s = u/s * 0.0254.
So 190 u/s = 4.83 m/s, 320 u/s = 8.13 m/s, 600 u/s^2 gravity = 15.24 m/s^2
(HL2 gravity is deliberately ~1.55x Earth - this floatiness is the feel).

| Item | Standing | Ducked | Tag |
|---|---|---|---|
| Hull size (x,y,z) | 32 x 32 x 72 | 32 x 32 x 36 | `[SDK]` gamerules view vectors |
| VEC_HULL_MIN | (-16,-16,0) | (-16,-16,0) | `[SDK]` |
| VEC_HULL_MAX | (16,16,72) | (16,16,36) | `[SDK]` |
| VEC_VIEW (eye offset) | (0,0,64) | (0,0,28) | `[SDK]` = `m_Local.m_vecViewOffset` at rest |
| Eye below hull top | 8 | 8 | derived |

Origin convention (the single easiest place to be off by 36 units):
Source player origin is at the **bottom-centre of the hull (feet)**, i.e.
GoldSrc's centre-origin bounds (-36..+36 standing, -18..+18 ducked) become
(0..72) and (0..36) in Source, and eye offset from origin is 64 / 28.
If `docs/WORLD.md` stores origin at hull centre, convert once at the
boundary: centre = feet + (0,0,36) standing or (0,0,18) ducked, and eye
offset from centre is then +28 standing, +10 ducked. Pick feet-origin
internally to match SDK source line-for-line; convert only if WORLD.md
forces centre-origin. State the choice in WORLD.md review.

Transition: `m_flDuckFraction` (0 stand .. 1 duck) eases eye offset and
hull with SimpleSpline over TIME_TO_DUCK 0.4 s / TIME_TO_UNDUCK 0.2 s
`[SDK]` shareddefs.h (HL2 branch, not TF's 0.2 duck). Hull swap is not
gradual: ducked hull applies when duck completes (or in air, immediately);
unduck is blocked if the standing hull at the new origin intersects -
CanUnduck traces the standing hull; if blocked, stay ducked. Eye offset
is interpolated even while the hull has already swapped (duck-jump eye
lag is a real HL2 feel feature; keep it).

Other hull zones exist for NPCs (`HULL_*` in shareddefs: human, wide-human
48 wide, tiny, small-centre, etc. `[RECALLED]`). Player uses only
HULL_HUMAN standing/ducked in v1; `kHumanHull` tables are an NPC concern
and out of scope. Player trace mask and hull trace itself: see WORLD.md.

Spawn eye: `info_player_start` origin is the feet origin; yaw/pitch from
its angles, roll forced 0 in v1 (see §9).

## 2. Movement math, exactly as Source does it

Order per sim step, mirroring `CGameMovement::PlayerMove` `[SDK]`:
1. CheckParameters - clamp input move amounts to effective maxspeed,
   apply surface speed factor (1.0 for world in v1), decay punch, roll.
2. CategorizePosition (ground/water) unless optimised-flat case.
3. Duck() - including HandleDuckingSpeedCrop, transitions, duck-jump.
4. LadderMove() - v1: stub returning false (§3, §10 exclusions).
5. Dispatch on movetype: MOVETYPE_WALK -> FullWalkMove, MOVETYPE_NOCLIP
   -> FullNoClipMove. FullWalkMove order:
   StartGravity (half-step) -> water branch OR jump check -> Friction
   (ground only) -> WalkMove or AirMove -> CategorizePosition ->
   FinishGravity (half-step) -> CheckVelocity (per-axis clamp).
   Water branch: WaterMove() then CategorizePosition().

Effective maxspeed (per step):
  clientMax = tier speed from §2.1, then
  maxspeed  = min(clientMax, sv_maxspeed) * surfaceFactor   (surfaceFactor=1 v1)
Input amounts (forward/side/up move, each -1..1 scaled in §6) are then
rescaled as a vector so their magnitude never exceeds maxspeed. Diagonal
(forward+side) therefore runs at maxspeed, not sqrt(2)x. Duck crop is an
extra 1/3 multiplier on the input amounts if ducked AND on ground.

### 2.1 HL2 SP speed tiers `[SDK]` (hl2_player.cpp, HandleSpeedChanges)

| Tier | Cvar | Default | u/s | m/s | Gate |
|---|---|---|---|---|---|
| Walk | `hl2_walkspeed` | 150 | 150 | 3.81 | IN_WALK (+walk, ALT) and not sprint/duck; forced ON if suit not equipped |
| Normal | `hl2_normspeed` | 190 | 190 | 4.83 | default with suit equipped |
| Sprint | `hl2_sprintspeed` | 320 | 320 | 8.13 | IN_SPEED (+speed, SHIFT), suit equipped, aux power > 0, debounced |
| Ceiling | `sv_maxspeed` | 320 | 320 | 8.13 | gamemovement cap; also scales noclip (x5) |

Suit/aux integration (see `docs/HEV_SUIT.md`): sandbox starts suit-equipped
with 0..100 aux power; campaign Chapter 1 starts without the suit (forced walk
150 and no sprint/flashlight). With the suit, Shift starts sprint (320 u/s)
only when aux >= 10 and drains 12.5/s while moving; aux idles 0.5 s then
recharges at 12.5/s. `MoveInput::gate_for_suit` applies the tier gating.

### 2.2 Core equations (ASCII; dt = sim step, all speeds u/s)

Wish direction (ground): take view yaw, zero pitch component, forward2d
and right2d normalised; wishvel = forward2d*fmove + right2d*smove;
wishspeed = |wishvel| after clamp to maxspeed; wishdir = wishvel/wishspeed.
In air the same, but velocity keeps its z component (see AirMove).

Friction (ground only, before accelerating; speed = |vel|):
  if speed < 0.1: no friction
  control = max(speed, sv_stopspeed)            [sv_stopspeed = 100]
  drop    = control * sv_friction * surfaceFriction * dt   [sv_friction = 4]
  newspeed = max(speed - drop, 0)
  vel *= newspeed / speed
Note the threshold: below 100 u/s the drop uses 100, so low-speed
stopping is abrupt and linear, not exponential. Sprinting at 320 loses
1280*dt u/s of speed per step before re-accelerating. `[SDK]` Friction()

Ground accelerate (WalkMove; vel.z forced 0 around it):
  current = vel . wishdir
  addspeed = wishspeed - current
  if addspeed <= 0: done
  accelspeed = min(sv_accelerate * wishspeed * dt * surfaceFriction, addspeed)
  vel += accelspeed * wishdir
`[SDK]` Accelerate(), sv_accelerate = 10. At 190 u/s this reaches top
speed in roughly 0.15-0.25 s from rest including friction interplay -
measure, do not hand-tune. X360 branch doubles stopspeed control; ignore.

Air accelerate - the famous quirk, preserved exactly:
  wishspd = min(wishspeed, GetAirSpeedCap())     [cap = 30 u/s]
  current = vel . wishdir
  addspeed = wishspd - current
  if addspeed <= 0: done
  accelspeed = min(sv_airaccelerate * wishspeed * dt * surfaceFriction, addspeed)
  vel += accelspeed * wishdir
`[SDK]` AirAccelerate()/AirMove(), sv_airaccelerate = 10, cap 30.
Two subtleties that ARE the HL2 air feel: (1) accelspeed uses the
uncapped wishspeed (so holding full input accelerates harder), while
addspeed uses the 30 cap; (2) steering wishdir sideways while moving
forward makes `current` small or negative, so each step can add up to
accelspeed along the new wishdir - velocity rotates and grows. This is
air-strafing/bhop. Do not "fix" it, do not clamp total speed in air.
Gravity still applies every step on top.

Gravity (split-step, `[SDK]` StartGravity/FinishGravity):
  vel.z -= gravity * dt * 0.5        (before move)
  ... move/collide ...
  vel.z -= gravity * dt * 0.5        (after move)
with gravity = sv_gravity = 600 `[SDK]` (HL2 branch of movevars;
other Source games default 800). The split is why discrete apex height
~ matches continuous v^2/(2g) at any reasonable dt.

Jump (`[SDK]` CheckJumpButton): requires ground entity, requires jump
button newly pressed (no auto-rejump while held/pogo across frames in
air: IN_JUMP latches in oldbuttons until released - note sv_autojump 0
default), ground surface jumpFactor (1.0 world v1):
  vz = sqrt(2 * sv_gravity * 21)  ~= 158.7, shipped HL2 uses flat 160.0
  (g_bMovementOptimizations path, asserting gravity==600)
Apex above feet = 160^2 / (2*600) = 21.3 u continuous; ~20-21 u discrete.
Air time up+down to same height ~= 2*160/600 = 0.53 s.
HL2-only jump boost `[SDK]`: if SP and not ducked, add forward bonus:
  pct = 0.5 if not sprinting else 0.1 (ducked: 0.1)
  bonus = |forwardmove_input| * pct, capped so |vel2d| + bonus <=
          maxspeed * (1 + pct); sign follows forward input.
i.e. a running normal-speed jump (190) leaves at up to 190+95=285 2D
speed decaying only via air quirk rules. This is why HL2 jumps feel
launched forward. Keep it; measure it (§10).

Clamp: per-axis |vel| <= sv_maxvelocity = 3500 `[SDK]` CheckVelocity().
There is no sv_maxgroundspeed in HL2 movevars (that name is Quake/other;
ground speed cap is the tier maxspeed above).

Bounce: sv_bounce = 0 `[SDK]`; ClipVelocity backoff = 1 + sv_bounce*(1 -
surfaceFriction) = 1, so walls are perfectly inelastic slides. See WORLD.md.

Step height: m_flStepSize, initialised from sv_stepsize = 18 `[SDK]`
cvar; assignment site in SP SDK not located in files read `[UNVERIFIED]`
- set stepSize = sv_stepsize at spawn, validate 18-up/19-blocked (§10).
DIST_EPSILON (0.03125 `[RECALLED]`) is added in step traces.

### 2.3 Constants table (movement)

| Name | Value | Units | Meaning | Conf. |
|---|---|---|---|---|
| sv_gravity | 600 | u/s^2 | world gravity, HL2 branch | `[SDK]` |
| sv_maxspeed | 320 | u/s | gamemovement ceiling (and noclip base) | `[SDK]` |
| hl2_normspeed | 190 | u/s | normal tier | `[SDK]` |
| hl2_walkspeed | 150 | u/s | +walk tier | `[SDK]` |
| hl2_sprintspeed | 320 | u/s | +speed tier (suit) | `[SDK]` |
| sv_accelerate | 10 | 1/s-ish | ground accel rate | `[SDK]` |
| sv_airaccelerate | 10 | 1/s-ish | air accel rate | `[SDK]` |
| GetAirSpeedCap | 30 | u/s | air add-cap (not a cvar) | `[SDK]` |
| sv_friction | 4 | 1/s-ish | ground friction coefficient | `[SDK]` |
| sv_stopspeed | 100 | u/s | friction control floor | `[SDK]` |
| sv_maxvelocity | 3500 | u/s | per-axis velocity clamp | `[SDK]` |
| sv_stepsize | 18 | u | step-up height | `[SDK]` cvar / `[UNVERIFIED]` wiring |
| sv_bounce | 0 | - | wall bounce multiplier | `[SDK]` |
| jump impulse | 160 | u/s | flat HL2 value at g=600 | `[SDK]` |
| GAMEMOVEMENT_JUMP_HEIGHT | 21 | u | design apex | `[SDK]` |
| GAMEMOVEMENT_JUMP_TIME | 510 | ms | duck-jump eye timer | `[SDK]` |
| sv_backspeed | 0.6 | - | registered; not applied in SP path read | `[SDK]`/`[UNVERIFIED]` |

## 3. Ground / air / water state machine

States: `grounded` (has ground entity = world), `airborne`, `water`
(level: feet/waist/eyes), `noclip`, plus duck sub-state and ladder
sub-state (stub). Transitions are recomputed every sim step, not latched.

Ground detection `[SDK]` CategorizePosition: trace hull from origin down
2.0 u (flOffset). If hit and plane normal z >= 0.7 (slope <= ~45.6 deg
from horizontal): grounded, surfaceFriction from surface (1.0 world).
If the full-hull trace fails on slope, TryTouchGroundInQuadrants tests
four sub-boxes; any shallow quadrant counts as ground. If still nothing,
or z-velocity > 140 (NON_JUMP_VELOCITY) upward: airborne. Was-ground
snap: StayOnGround traces up 2 then down m_flStepSize, and repositions
if it finds ground within that (normal.z >= 0.7, delta > 0.5*coordres) -
this is the downhill glue; walking down stairs/slopes must not go
airborne for a frame (that would kill friction and feel wrong).

Stepping `[SDK]` StepMove, called from TryPlayerMove when blocked:
1. Snapshot pos/vel. Try the plain move ("down" result).
2. Reset. Trace up stepSize+eps (if blocked up: startsolid -> down result
   is final). TryPlayerMove at raised height ("up" result). Trace down
   stepSize+eps; if that trace hits normal.z < 0.7 (steep/air), discard
   up result, keep down result.
3. Else compare horizontal distance travelled: farther result wins;
   velocity.z copied from down result. outStepHeight += gained z.
Net effect: smooth 18 u auto-step with no visible teleport (rise happens
within the same step, spread over the move), and walking down a ledge
<= stepSize snaps down. A 20 u ledge blocks (then jump 21 u clears it -
by design, tight).

TryPlayerMove/ClipVelocity plane clipping, bump counting (max 4-5
planes), and stuck detection (CHECK_STUCK_INTERVAL_SP 0.2 s `[SDK]`)
are collision-layer concerns: follow WORLD.md, but the call contract is
here: input destination, output final origin + clipped velocity + first
blocking trace. Corner-case parity (exact slide ordering) is WORLD.md's.

Water `[SDK]` CheckWater: point samples at feet+1, hull midpoint, eye.
Levels: 0 none, 1 feet (no WaterMove; ground rules plus swim-up jump
sets vz=100), 2 waist (WaterMove), 3 eyes. Entering water records entry
time (splash timing, audio later). WaterMove `[SDK]`:
  wishvel from view forward/right (full 3D forward incl. pitch) +
  side move; if IN_JUMP: wishvel.z += clientMaxSpeed (swim up);
  else if no move input: wishvel.z -= 60 (sink drift);
  else: wishvel.z += upmove + clamp(2*fmove*forward.z, 0, clientMaxSpeed)
    (looking up while pressing forward swims up harder - keep).
  wishspeed capped to maxspeed, then *= 0.8   (top water speed = 0.8*tier)
  friction: newspeed = speed - dt*speed*sv_friction*surfaceFriction
    (yes, sv_friction=4, not sv_waterfriction - see §0; verify shipped)
  accelerate with sv_accelerate using same add/cap maths as ground.
  Then a StepMove-style down-snap (up stepSize+1 trace) like WalkMove.
Swim down: there is no dedicated sink key in HL2 SP WaterMove except
releasing jump/input (sink drift -60 wish) and pitching down + forward.
Duck in water does not sink you in v1 `[UNVERIFIED]` - measure.
Water-jump (exiting onto a ledge): CheckWaterJump/WaterJump state with
timer - out of scope detail for v1; allow Jump-in-water vz=100 at waist+
to pop out, revisit if a test map needs it. Contents currents
(CONTENTS_CURRENT_*) add base velocity - ignore in v1 (no base velocity
at all: no trains/conveyors either; vel is world-relative only).

Ladders `[SDK]`: implemented from HL2 usable-ladder data. `engine-world`
parses `func_useableladder` (`point0`/`point1` feet-origin endpoints ordered
bottom->top, `StartDisabled`, spawnflag `1` fake ladders), paired
`func_ladderendpoint` entities (`target` -> `targetname`, creating the same
usable ladder at map start), legacy `func_ladder` brush entities (`model
"*N"` AABB volume) and `info_ladder_dismount` nodes within Source's 100 u
search radius; the list is exposed through `CollisionQuery::ladders()`.
`PlayerController` attaches while moving forward (W) looking at a climbable
ladder within 32 u (64 u when nearly aligned; line-of-sight trace required;
8 u pull-back like HL2 `LookingAtLadder`), or looking along the axis within
16 u of an endpoint. While attached (`MOVETYPE_LADDER` equivalent, gravity
off): W/S climb vertically at `MAX_CLIMB_SPEED = 200`, A/D slide laterally
(`150 u/s`) clamped to the ladder half-width (point ladders default 24 u;
brush volumes use their AABB half-width across the face), crouch/duck
retains the ladder with the ducked hull, and Jump detaches with
`m_vecLadderNormal * 270` away from the face plus `+50 Z` unless looking
down, with a 0.4 s reattach cooldown. Reaching the top/bottom endpoint while
still pressing W/S selects a validated `info_ladder_dismount` node (node
origin + 1 u hull-free, preferred in front / nearest on that endpoint side)
and moves there via a short smooth forced-move transit (HL2
`StartForcedMove`), preserving yaw/pitch for camera continuity; with no
valid node the player simply detaches at the endpoint. Mounting is upward
only (approaching from below); descending from a top platform via the ladder
is not modelled (dropping/jumping down still works).

Movetypes v1: MOVETYPE_WALK and MOVETYPE_NOCLIP only. NOCLIP
`[SDK]` FullNoClipMove(sv_noclipspeed=5, sv_noclipaccelerate=5):
maxspeed = sv_maxspeed * 5 = 1600 u/s; input amounts *5; same
Accelerate + sv_friction bleed as ground; no gravity, no collision,
origin += vel*dt directly. Quirk: IN_SPEED during noclip halves the
move *amounts* (factor /= 2) while maxspeed stays 1600 - i.e. Shift is
slow-precision-fly. Preserve (cheap, and screenshot-capture users will
thank us). Jump/duck in noclip: up/down move amounts come from
IN_JUMP/IN_DUCK mapping to upmove in §6.

## 4. Camera and view

Angles: yaw/pitch in degrees, float, yaw unbounded accumulation wrapped
to (-180,180] only when feeding trig (Source wraps >180 by -360 in
CheckParameters `[SDK]`); pitch clamped to [-cl_pitchup, +cl_pitchdown]
= [-89, 89] `[SDK]` in_mouse.cpp (sign: pitch positive = looking down in
Source convention; convert once at the camera boundary). Roll: CalcRoll
with sv_rollangle=0, sv_rollspeed=200 `[SDK]` gives roll 0 always in v1;
keep roll a field, always 0, for view-punch compatibility.

FOV truth `[RECALLED]` + wiki: `fov_desired` engine default 75, HL2 SP
ships it archived at 90, clamp min 75 in SP (console echoes both).
HL2/us: default_fov... the effective desire is 90. Aspect handling is
**vertical-locked to the 4:3 baseline**: at aspect A, horizontal FOV =
2*atan( tan(90/2 deg) * A / (4/3) ). At 16:9 that is 106.26 deg
horizontal, 73.74 deg vertical; at 4:3 exactly 90/73.74; portrait/narrow
stays >=90 horizontal by the same formula (vertical shrinks).
Implement exactly this; "90 horizontal everywhere" is the common wrong
port and is instantly visible in screenshot diffs. `viewmodel_fov`
(54 `[RECALLED]` HL2) is deferred with the viewmodel (§10).
fov cvar (cheat `fov` command) overrides desire per-player; support
`fov` as a dev cvar setting desired directly, clamps [5..170] SP `[SDK]`
GetFOV min-clamp logic, verify upper clamp in shipped build.

View punch: `m_Local.m_viewPunchAngle` (vec3, decays exponentially,
DecayPunchAngle in CheckParameters `[SDK]`) is *added to angles after
simulation/interpolation* at render. v1 has no punch sources (no
weapons/explosions/landing punch §5 may add one) - implement the field
and application point, always zero, so later sources drop in. Must not
feed punch back into wishdir: movement uses unpunched view angles +
punch only in CheckParameters' v_angle for... note SDK adds punch into
mv angles used for movement basis. HL2 punch is ~0 in v1 so moot; flag
when implementing landing punch.

Eye position per render frame: origin (interpolated, §7) + viewOffset
(duck-interpolated, §1) + bob/land offsets (§5). Eye angles = yaw/pitch
(interpolated along shortest arc) + punch. No camera smoothing/lag in
Source - eye is rigidly attached; do not add spring smoothing, it is
the most common invented "improvement" that breaks feel.

Keyboard look: cl_yawspeed 210, cl_pitchspeed 225 deg/s `[SDK]`
in_main.cpp, applied when arrow keys bound to look (not default binds
in HL2 SP except legacy). Support cvars + arrow fallback; mouse is primary.

## 5. Head bob, landing dip, step punch

Honesty box: in Source, `cl_bob*` demonstrably drives **viewmodel** bob;
eye bob in HL2 SP is subtle and its exact SDK site was not in the files
read for this draft `[UNVERIFIED]`. What follows is the GoldSrc/Source
viewmodel-bob formula family, applied to the eye at small amplitude,
preserving the cvars and phase behaviour. Ship behind cvars defaulting
to these values, then A/B against shipped HL2 with `cl_bob 0` in the
real game toggled (measurement in §10). If shipped HL2 eye bob is 0 at
default cvars, set our eye application to 0 and keep cvars for the
future viewmodel - do not invent eye bob.

Cvars `[RECALLED]` (HL1-lineage defaults, also wiki-listed for Source
games; CS2 differs - see References):
  cl_bobcycle 0.8   (seconds-ish cycle divisor; smaller = faster bob)
  cl_bob       0.002 (amplitude scale)
  cl_bobup     0.5   (fraction of cycle spent rising)
  cl_bob_lower_amt 5 (lowering amount when stopped/starting `[UNVERIFIED]`)
  cl_bob_version ... ignore (CSGO-era).

Formula (per render frame, NOT sim step - bob is presentation):
  speed2d = |vel.xy| of sim state
  bobTime += frameDt * speed2d * 0.??   -- phase advances with distance
Reconstructed GoldSrc V_CalcBob shape `[RECALLED]`:
  bobTime += dt * lastSpeed2d            (distance-based phase)
  cycle   = bobTime / cl_bobcycle  (scaled - verify constant in-game)
  bobZ    = speed2d * cl_bob * sin(cycle * 2*pi)         [vertical]
  bobX    = speed2d * cl_bob * 0.5 * sin(cycle * pi)     [fore/aft, phase/2]
  with cl_bobup shaping the up/down asymmetry vs cl_bob_lower_amt
  used to sink the viewmodel as bob starts from rest.
Source viewmodel variant `[RECALLED]`: lateral bob uses cos, vertical
uses sin(bobTime * pi) (half-cycle), and amplitude is scaled by
cl_bob * speed2d * (something ~0.003-0.01) then clamped. The exact
constant is a measurement job (§10): record eye z vs time at constant
190 u/s in shipped HL2 (cl_showpos gives origin, not eye - so record
a fixed-look screenshot sequence or accept viewmodel-only and zero
eye bob in v1). Decision for v1 ship: eye bob amplitude 0 by default
behind `cl_bob` cvars, viewmodel bob deferred; landing dip implemented
(below) because it is clearly present in HL2 feel. Revisit only with data.

Landing dip `[SDK]` partial: `m_Local.m_flFallVelocity` = -vel.z while
airborne, zeroed on ground. On landing HL2 applies a downward view
kick scaled by fall velocity (and weapon bob dip). Implement:
  prevFall = -vel.z just before CategorizePosition finds ground
  if prevFall > threshold (~200 `[UNVERIFIED]`):
      landDip = min(prevFall * 0.??, cap)   -- start value, decays
      eyeZ -= landDipEnvelope(t)  (fast down ~80ms, recover ~250ms,
                                   critically damped; tune by trace)
  plus step-sound punch `m_outStepHeight` accumulated in StepMove feeds
  footstep timing later (audio excluded v1, but land dip uses the same
  transition event). Numbers `[UNVERIFIED]` - measure: fall from known
  heights, screenshot eye offset over time (§10). A too-strong dip is
  worse than none; conservative small dip is the safe default.

## 6. Input (winit)

Event model: winit window is the only input source in v1. Enable raw
mouse (winit relative DeviceEvent::MouseMotion, cursor grab + hide).
Raw deltas are counts; OS pointer acceleration must not enter - use
raw events only, never cursor-position deltas. On platforms where
winit raw motion is unavailable, fall back to cursor-position deltas
and note the feel risk in release notes.

Mouse feel `[SDK]` in_mouse.cpp, port values not platform defaults:
  sensitivity = 3.0 (default, archived)   m_yaw = 0.022 deg/count
  m_pitch = 0.022 deg/count (server-bounded: without sv_cheats only
  +-0.022 allowed - v1: allow any, it is a local viewer; note deviation)
  m_filter = 0 (off). When 1: delta = 0.5*(this + previous) per axis.
  m_customaccel = 0 (off, default). Modes 1-4 exist `[SDK]`; v1 support
  mode 0 only, modes 1+ `[UNVERIFIED]`/deferred - raw-input users expect 0.
  yawDeg -= dx * sensitivity * m_yaw     (sign per winit dx direction)
  pitchDeg -= dy * sensitivity * m_pitch ... then clamp +-89.
  ("m_pixels_per_degree" is the same product inverted:
   counts per 360deg = 360 / (3*0.022) = 5454 counts/rev at defaults.)
No acceleration curve, no smoothing beyond optional m_filter 2-tap.
Keyboard-turn rates cl_yawspeed/cl_pitchspeed from §4.

Binds: Source model is command strings executed on key down/up:
`+forward` while held, `jump` momentary, etc. v1 simplifies (say so in
code docs): a bind table maps physical key -> button bit(s) sampled
each sim step, plus a minority of momentary console commands. We do
NOT implement usercmd serialisation, prediction, or `+attack` repeat
semantics. Button bits needed: IN_FORWARD, IN_BACK, IN_MOVELEFT,
IN_MOVERIGHT, IN_JUMP, IN_DUCK, IN_USE, IN_SPEED, IN_WALK, IN_ATTACK
(attack unused v1, bind accepted-noop), plus noclip up/down aliasing:
IN_JUMP = up, IN_DUCK = down while noclip (matches WaterMove/NoClip
usage of upmove).

Default binds `[LOCAL]` hl2/cfg/config_default.cfg (verified on disk):
ESCAPE cancelselect, ` toggleconsole, W +forward, S +back, A +moveleft,
D +moveright, SPACE +jump, CTRL +duck, E +use, C impulse 50 (noclip
toggle in HL2! useful dev parity), R +reload, ALT +walk, SHIFT +speed,
MOUSE1 +attack, MOUSE2 +attack2, F impulse 100 (flashlight), 1-7 slots,
MWHEELUP/DOWN invprev/invnext, Q lastinv, F5 jpeg, F6 save quick,
F9 load quick, Z +zoom, G phys_swap, PAUSE/NUMLOCK pause, X bug_swap.
macOS variant in same file: ALT +duck, LWIN +walk, CTRL unbound.
v1 maps the movement subset above + ` toggleconsole + C impulse 50
(noclip) + F6/F9 stubs; accepts-and-ignores the rest (parse, no-op,
console echo once). HL2 has NO sprint-by-default confusion: SHIFT is
+speed (sprint, suit-gated §2.1), ALT is +walk (150). There is no
"hold Shift to walk slowly" in HL2 - that is GoldSrc/HL1.

Move amount scaling: Source builds forwardmove from cl_forwardspeed
(400 HL2-branch `[RECALLED]` / 450 in the other SDK branch - resolve
in shipped build; it only matters via clamping + jump boost, §2)
times key state, sidemove from cl_sidespeed, upmove from cl_upspeed
320. In v1 simpler model: fmove/smove/upmove = -1/0/+1 keys, then
wishvel magnitude clamped to maxspeed - equivalent *except* jump-boost
uses clamped forwardmove (use post-clamp value, §2.2). Analog sticks:
out of scope v1 (desktop targets), note as such.

Focus/pause: losing window focus must clear held bits and pause sim
(no stuck-forward on alt-tab, no giant dt on return; §7 clamp covers
dt). ESC releases grab (pause menu stub) rather than exiting.

## 7. Command / timing model - decision

Truth `[RECALLED]` engine behaviour: HL2 SP is **not tick-quantised**.
Movement integrates once per rendered frame with variable
`gpGlobals->frametime` (= host_frametime, clamped to a max of ~0.05 s
per frame in the engine, so below ~20 fps the game runs in slow motion
rather than taking huge steps; HOST_FRAMETIME/MAX_FRAMETIME plumbing
`[UNVERIFIED]` exact constant in the 20thA build - measure by forcing
low fps). At 144-240 fps this is effectively continuous; at 30 fps the
discrete maths in §2 measurably differs (jump apex a few % low, air
accel bursts coarser, bhop timing coarser). Real HL2 has this variance;
players feel "60fps vs 240fps HL2" as slightly different. We will not
reproduce fps-dependent feel - determinism matters more for a viewer
that must diff against traces (§10).

Decision: **fixed-step sim at 120 Hz, render interpolation, no
prediction.** Accumulator: simDt = 1/120 s; each render frame adds
min(frameDt, 0.05 s) (the 0.05 slow-mo clamp, scaled by host_timescale)
to the accumulator, runs whole steps, keeps prev/curr sim states,
renders eye at prev + (curr-prev)*alpha (shortest-arc for angles).
Input/button state and view angles are sampled at render-frame time
and queued for all sim steps that frame (angles applied once per
render frame, held constant across that frame's substeps - matches
Source's once-per-frame cmd angles). Justification: (a) walk/jump/air
maths converge to the continuous Source intent at 120 Hz (error <1%
vs per-frame at high fps; validate in §10), (b) identical results at
60/120/240 Hz displays and in headless trace replay, (c) 120 Hz keeps
step/ground transitions crisp (8.3 ms worst-case eye lag from
interpolation, vs 16.7 ms at 60 Hz physics - imperceptible for walking,
and the only alternative, per-frame variable dt, reintroduces every
fps-variance bug above plus trace non-determinism).
Pitfalls accepted: bhop-grade air-strafe gains will differ from a
240 fps HL2 run by small amounts (documented, bounded in §10);
jump-height variance at low *sim* fps disappears (a feature).
host_timescale (default 1) multiplies accumulated time before stepping;
0 pauses. `host_framerate 0` cvar (force fixed frame time) is a dev
option mapped to fixed dt override - support as timescale alias `[UNVERIFIED]`.

## 8. Cvars and console

Minimal cvar registry: name, string value, derived float/int/bool,
flags subset {ARCHIVE, CHEAT, CLIENTDLL(=local), REPLICATED(=dev-only
here), NOTIFY}, default string, min/max bounds optional, help text.
Single-process viewer: "server" cvars (sv_*) and "client" cvars (cl_*)
live in one table; sv_cheats gates CHEAT-flagged changes when 0
(default 1 in our dev viewer? - decide: default sv_cheats 1 for a map
viewer, documented deviation; `sv_cheats 0` then restricts fov/m_pitch
etc. as Source does). ARCHIVE cvars persist to our config file on
change (debounced write), matching Source save-on-change behaviour.

Console: uknown-line tokenizer supporting quotes, `;` separators,
`//` comments, `exec <file>`, `bind`/`unbind`/`unbindall`, `cvarlist`.
Command registration (name -> fn): noclip, god (noop in v1, accepted),
sv_cheats, cl_showpos (dev overlay position/velocity readout),
host_timescale, quit, plus movement cvars in §2/§4/§5/§6 tables,
fov_desired, sensitivity, m_yaw, m_pitch, m_filter, cl_pitchdown/up.
Unknown commands: echo `Unknown command: "x"` once (Source-like),
never crash. A shipped-HL2 config.cfg full of weapon binds must parse
cleanly in v1 - tolerance is a requirement, not polish.

Config files (Source order, `[RECALLED]` - verify against shipped build
behaviour in §10): engine built-in defaults -> `cfg/config_default.cfg`
equivalent built-in binds (if no user config; our copy ships compiled-in
from the `[LOCAL]` file in §6) -> user `cfg/config.cfg` (binds + archived
cvars, written by the game) -> `cfg/autoexec.cfg` (user overrides,
executed after config.cfg in Source `[RECALLED]`) -> map cfg
`cfg/<mapname>.cfg` if present, and HL2 chapter cfgs (chapterN.cfg are
near-empty `[LOCAL]`). Do not invent additional files (e.g. a
`cfg/<game>.cfg` step) without evidence. Our v1 search path:
`<gamedir>/cfg/config.cfg`, `<gamedir>/cfg/autoexec.cfg` (HL2 gamedir
support is read-only reference; our own config lives in
`~/.config/source1-viewer/` or next to exe - decide in implementation,
keep HL2-format syntax identical).

Syntax essentials: `bind "w" "+forward"`, `bind "SPACE" "+jump"`,
`unbind "w"`, `setinfo name "..."` (accepted, stored, unused v1),
`name "Gordon"` cvar, `alias` (support simple alias expansion - HL2
configs use it; `[UNVERIFIED]` scope: non-recursive, one level).
Dev console UI: egui overlay is acceptable and recommended (immediate
mode, zero new windowing deps beyond winit+wgpu integration, text
input + history + completion later). Toggle on backtick key (bind
`toggleconsole`), tilde also accepted. Console must not steal raw
mouse when closed; when open, release grab.

## 9. Developer conveniences

- `noclip` (+ `impulse 50` on C): toggles MOVETYPE_NOCLIP; entering
  noclip zeroes velocity effect next step (gravity off, friction bleed
  in FullNoClipMove handles decel - do not hard-zero: the bleed feel is
  part of screenshot flying).
- `god`: accepted no-op (nothing hurts you in an empty world).
- Spawn: first `info_player_start` in BSP entity lump (WORLD.md
  provides entity list); origin at its origin, yaw/pitch from angles
  (Source reads pitch too; roll from entity ignored -> 0, note:
  wiki warns roll "can't be reset without cheats" `[RECALLED]` - we
  reset, deviation accepted for v1). No matching entity: fall back to
  world bounds centre + 64 u above the highest ground trace there;
  `point_viewcontrol` entities ignored entirely in v1.
- Pose save/restore JSON: {map, origin[3], vel[3], yaw, pitch,
  duckFraction, grounded, waterLevel, movetype, fov_desired}
  - `savepose <file>` / `loadpose <file>` console commands; used for
  golden-image captures and trace replay start states (§10). Fixed
  pose screenshot camera: same JSON loaded with sim paused, camera at
  exact eye pose, render N frames, dump PNG - the golden-image path.
- `host_timescale 0` pause-frame; `cl_showpos 1` overlay: origin,
  velocity (2D + z), ground/air/water, fps, sim dt. This overlay is
  also our trace-diff display.
- Speedometer: cl_showpos already prints speed `[RECALLED]` in HL2 -
  ensure ours prints `vel2d` and `vel3d` explicitly.

## 10. Parity validation plan

Method first (details in References ground-truth trace): capture real
HL2 numbers with `sv_cheats 1`, `cl_showpos 1`, scripting inputs via
binds/console (`+forward` hold, timed `+jump`), on a flat long map area
(e.g. d1_town_01 courtyard) and in our viewer with the recorded input
script. Diff numerically (position/velocity time series), never eyeball.
Constants status summary (full table in §2.3, §4, §6):

| Check | Expectation | Tolerance | Verified by |
|---|---|---|---|
| Normal flat speed | 190 u/s cruise | +-1 u/s at steady state | cl_showpos vel, timed 1000 u run |
| Walk (+walk) / Sprint (+speed) | 150 / 320 u/s | +-1 | same, suit-equipped save |
| Ducked ground speed | tier/3 (63 / 107 sprint) | +-2 | HandleDuckingSpeedCrop prediction |
| Jump apex | 20-21.5 u above feet | +-0.5 u | cl_showpos z max, timed jump |
| Jump airtime (flat) | ~0.53 s | +-0.03 s | frame-counted |
| Forward jump 2D launch speed | up to 285 (normal) | +-5 | jump-boost formula §2.2 |
| Air-strafe gain | positive, unbounded by cap | sign + order | scripted strafe test |
| Step up 16 u / 18 u ledge | succeeds | pass/fail | test corridor BSP or edited map |
| Step up 20 u ledge | blocked (jump clears) | pass/fail | same |
| Ducked eye height | 28 u above feet | +-0.1 | screenshot + trace |
| Slope stand limit | normal.z >= 0.7 stands | boundary | ramp test map |
| Water top speed | 0.8 * tier | +-3 u/s | pool test, cl_showpos |
| FOV at 16:9 | vert 73.74 / horiz 106.26 at fov_desired 90 | +-0.5 deg | screenshot vs known geometry |
| Mouse 360 | 5454 counts @ sens 3, m_yaw .022 | exact by construction | raw count injection test |
| 0->full speed time (190) | measure in HL2 first | +-10% | accel formula prediction |

Risks ranked: (1) acceleration feel if tier speeds are misread as
sv_maxspeed (320 everywhere) - the viewer would feel like HL2DM, not
HL2 SP; (2) air cap/jump boost omitted -> jumps feel dead; (3) origin
convention off-by-36 -> eye in floor; (4) step-move absent -> stairs
stutter. Validate in that order.

## 11. Deliberate exclusions for v1 (with rationale)

- Weapons, viewmodel, viewmodel_fov/bob, attack/use effects: no combat
  in a map viewer; `+use` accepted-noop. Removes punch sources, zoom.
- NPCs/entities beyond info_player_start spawn + func_ladder data
  exposure: no AI/physics/animation in scope; static world only.
- Ladders (MOVETYPE_LADDER): implemented (see §3) for
  `func_useableladder`, paired `func_ladderendpoint` entities and legacy
  `func_ladder` brush volumes, including `info_ladder_dismount` transit;
  auto-mount is forward/upward only (no +USE-only mount or top-down mount).
- Triggers, doors, trains, conveyors (base velocity): world is static;
  trigger attempts are pass-through. Several HL2 sequences break -
  acceptable for a viewer; note in map-compat list.
- Footstep/swim/jump audio, surface properties beyond friction=1.0:
  audio is a later phase; surface data hooks kept (jumpFactor,
  surfaceFriction fields defaulting to 1.0).
- Prediction, rollback, networking, usercmd serialisation: single
  local player, fixed-step deterministic sim (§7) replaces prediction.
- Suit power drain, sprint debounce and pre-suit forced-walk are implemented
  in `docs/HEV_SUIT.md` (HL2 aux constants; sticky-sprint cvar and HL2
  Episode Two's separate flashlight battery are not modeled).
- Vehicles, zoom/iron-sights FOV, third-person: out of scope entirely.
- Water-jump ledge exit polish, currents: basic swim (§3) only.

## References

Authority: shipping build measurements first, then SDK source, then
wiki. URLs below are plain (no tracking); wiki pages marked *confirmed*
were returned by search on 2026-12-13, others are the canonical titles
used by the wiki's own console-command lists (Anubis bot-wall blocked
direct fetch at draft time, so treat unconfirmed titles as "check
before citing in code comments").

SDK 2013 SP source (raw, commit-pinned during drafting):
- https://github.com/ValveSoftware/source-sdk-2013 (sp/ tree: game/shared/gamemovement.cpp, movevars_shared.cpp, game/server/hl2/hl2_player.cpp, game/client/in_mouse.cpp, game/client/in_main.cpp, game/shared/shareddefs.h)

Valve Developer Community wiki:
- CGameMovement (class/movement articles; also search "Usercmd", "Frame Order"): https://developer.valvesoftware.com/wiki/CGameMovement
- sv_gravity: https://developer.valvesoftware.com/wiki/Sv_gravity
- sv_accelerate / sv_airaccelerate / sv_friction / sv_maxspeed (via Console Command List/S): https://developer.valvesoftware.com/wiki/Console_Command_List/S
- sv_friction: https://developer.valvesoftware.com/wiki/Sv_friction
- cl_bob / cl_bobcycle / cl_bobup: https://developer.valvesoftware.com/wiki/Console_Command_List (C-section; individual Cl_bob* pages may be redlinks - check)
- fov_desired / Field of View: https://developer.valvesoftware.com/wiki/Fov_desired and https://developer.valvesoftware.com/wiki/Fov
- config.cfg / bind syntax: https://developer.valvesoftware.com/wiki/Config.cfg and https://developer.valvesoftware.com/wiki/Bind
- autoexec.cfg: https://developer.valvesoftware.com/wiki/Autoexec.cfg
- info_player_start: https://developer.valvesoftware.com/wiki/Info_player_start
- sv_cheats: https://developer.valvesoftware.com/wiki/Sv_cheats
- cl_showpos: https://developer.valvesoftware.com/wiki/Cl_showpos
- Developer console: https://developer.valvesoftware.com/wiki/Developer_Console
- List of Half-Life 2 console commands and variables: https://developer.valvesoftware.com/wiki/List_of_Half-Life_2_console_commands_and_variables
- Dimensions (Half-Life 2 and Counter-Strike: Source) - hull/FOV measurements: https://developer.valvesoftware.com/wiki/Dimensions_(Half-Life_2_and_Counter-Strike:_Source)
- Gravity (600 HL vs 800 default discussion): https://developer.valvesoftware.com/wiki/Gravity

### Wiki vs behaviour - where to trust the shipped build

For every constant below, the wiki (which aggregates many Source games
and old list dumps) and the 20th Anniversary HL2 build can disagree;
the shipped build wins, always. Measure as stated, then update §2.3:

| Constant | Wiki/common claim | Shipped-build check |
|---|---|---|
| sv_gravity | 600 (HL) / 800 (generic Source) | `sv_cheats 1; sv_gravity` echo; timed fall distance |
| sv_maxspeed 320 | wiki lists 320 | echo it, then cl_showpos cruise: expect 190 normal - proves tier overrides |
| hl2_normspeed etc. | rarely on wiki | echo cvars; timed 1000 u runs at walk/normal/sprint |
| sv_accelerate/airaccelerate 10 | wiki 10/10 (CS variants differ) | echo; 0-to-cruise time from cl_showpos samples |
| sv_friction 4 / stopspeed 100 | wiki 4 / 100 | echo; release-key stopping distance at 190 |
| Jump impulse | wiki silent; forums claim 268.3 | apex via cl_showpos z (expect ~21 u) - settles 160 vs 268 |
| sv_stepsize 18 | wiki 18 | echo; 18 u ledge test (§10) |
| Water friction/accel | wiki: sv_waterfriction 1, sv_wateraccelerate 10 exist | echo both; pool speed test decides if WaterMove uses them (expect 0.8*tier, friction 4) |
| sv_backspeed 0.6 | wiki lists it | backpedal cruise speed test (expect = tier if unused) |
| cl_bobcycle 0.8 / cl_bob 0.002 / cl_bobup 0.5 | wiki lists per-game tables that vary (CS2: 0.98...) | echo in HL2; toggle cl_bob 0 vs default screenshot sequence |
| fov_desired 90 | HL2 list: 90; engine def 75 | echo cvar (shows both values); screenshot geometry at 16:9 |
| Duck speed | wiki silent | crouch-walk cruise (expect tier/3) |
| sensitivity 3, m_yaw 0.022 | wiki lists | echo; count raw deltas for a 360 turn |

### Ground-truth movement trace capture (method)

Boot the shipped HL2 (20th Anniversary) with a clean profile, console
open: `sv_cheats 1`, `cl_showpos 1`, echo and record every cvar in the
table above (`cvarlist` dump to file), `fps_max 0` plus a second pass
locked at 60 and 240 fps (fps-dependence is a thing to record, not hide).
For each test (flat cruise, walk, sprint, duck-walk, standing jump,
running jump, air-strafe arc, 16/18/20 u ledge, pool swim, ramp), start
from a saved pose (`savepos` equivalent: note cl_showpos origin/yaw,
then relaunch to it), drive input deterministically with held binds
(`+forward`, `+jump` tap via timed keybind script or a simple
AutoHotkey/sendinput driver - human timing is not reproducible enough),
and capture cl_showpos lines with timestamps (console log + screen
record at known fps as backup; cl_showpos prints pos/vel/angle at
render rate). Parse to CSV (t, origin, vel, yaw), commit under
`tests/traces/hl2/` with the cvar dump and fps noted. Our viewer replays
the identical input script + start pose through the fixed-step sim and
diffs CSV-vs-CSV (max/RMS error per channel, first-divergence step
reported). Acceptance: steady speeds exact, jump apex/airtime within
§10 tolerances, no first-divergence earlier than the first collision
event on flat tests. Eyeball checks are for screenshots only - movement
parity is a numeric diff or it did not happen.
