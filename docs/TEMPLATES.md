# Map Templates (`point_template` / `env_entity_maker`)

Runtime spawning for Source map templates is implemented across
`engine-entities`, `engine-story` and the app bridge.

## Parse and lifecycle

- `point_template` slots are read from numbered `templateNN` /
  `TemplateNN` keys (zero-padded or bare numbers, numeric slot order;
  trailing `name*` wildcards expand against matching targetnames).
- Entities referenced by any `point_template` slot are tagged as **template
  sources** at map load: `EntitySystem::is_template_source(id)` is true and
  map output resolution (`EntitySystem::resolve_target`) treats them as
  latent until clones exist, while `entities()` / `find_by_name()` still
  expose them for tools/tests and existing app map-load registration paths
  keep their historical source-entity coverage. Spawned clones are recorded
  via `template_source_of(clone)`; vehicles replace a source-entity fallback
  with its clone instead of duplicating it.
- `point_template` inputs: `ForceSpawn` (aliases `Spawn`) clones the template.
  `Kill` stops future spawns. Direct `ForceSpawn` anchors the template's own
  origin/angles, reproducing the authored map positions.
- `env_entity_maker` inputs: `ForceSpawn`, `ForceSpawnAtEntity` (parameter is
  a targetname; uses that entity's world origin/angles) and
  `ForceSpawnAtPosition` (parameter is whitespace/comma separated
  `x y z [pitch yaw roll]`; missing angles keep the maker's angles). Plain
  `ForceSpawn` anchors at the maker's current world origin/angles, so groups
  are relocated by `maker - template` exactly as Source does when a maker is
  moved/parented. `Kill` stops future spawns.
- Missing `ForceSpawnAtEntity` targets / malformed position parameters fall
  back to the maker's own pose rather than dropping the request.

## Cloning semantics

`EntitySystem::spawn_template_from(template_id, origin, angles)` clones every
resolved source into fresh sequential `EntityId`s:

- classname, targetname, keyvalues, model, model bounds, spawn flags and
  `parentname` are preserved; origin/angles are relocated relative to the
  `point_template` origin/angles;
- entity state is rebuilt from keyvalues with fresh per-class runtime state
  (`StartDisabled`, output fire counts, trigger volumes, mover/door/button
  state, etc.);
- outputs (including runtime `AddOutput` additions) are copied with reset
  fire counts. `AddOutput` accepts Source's native
  `"<output> <target>:<input>:<param>:<delay>:<times>"` form and the
  comma-separated variant; `!self`/`!caller`/`!activator`/`!player` targets
  work as usual;
- parent links among clones resolve to the matching clone in the batch first,
  then to live non-template entities by name, with parent-relative offsets;
- clones are recorded via `template_source_of(clone)` and
  `template_source_has_spawned(source)`. Repeated `ForceSpawn` inputs create
  new instances from the original sources; ticking never re-spawns and
  re-syncing the app runtime is idempotent.

`OnEntitySpawned` output semantics:

- Point-template direct spawns fire the `point_template`'s output with the
  comma-separated template slot names as the parameter (preserving existing
  story tests).
- `env_entity_maker` spawns fire the maker's `OnEntitySpawned` (using its
  mapped output parameter, as before) and then the referenced
  `point_template`'s `OnEntitySpawned` with the template slot names.
- Spawns are applied to the entity world before `OnEntitySpawned` outputs are
  forwarded, so outputs targeting spawned entities resolve to live clones.

## App registration

`Gameplay::flush_story` drains `StoryRuntime::take_template_spawn_requests()`
and applies each request through `EntitySystem::spawn_template_from`, then
registers every clone:

- NPC classes enter `NpcWorld` (preloaded MDL/placeholder model cache,
  equipment and animator slots extended in lockstep);
- physics props, crates, breakables, pickups and wall stations enter
  `InteractWorld` (preloaded model bounds, physics body side tables grow on
  the next step);
- dynamic `prop_dynamic` and brush-model movers preload their model assets
  at map load and enter the dynamic render list;
- story classes get `StoryRuntime::register_entity` state;
- vehicles are picked up by `VehicleRuntime::sync_spawned_from_entities`
  (called from `App::process_story_events` after `TemplateSpawn` events).

Template-spawned triggers, doors and other `engine-entities` classes tick
automatically once cloned because they live in the same `EntitySystem`.

## Vehicles and fallback relocation

Shipped canal maps author `prop_vehicle_airboat` inside
`global_newgame_template`; `logic_auto` on `OnNewGame` sends `ForceSpawn` to
`global_newgame_entmaker`, so the spawned airboat enters the playable canal
at the maker-relocated position. A latent vehicle source is materialized as
a fallback only until a clone exists, then replaced by the clone without
duplicating it. Toxic-slime surfaces (`nature/toxicslime*`) are included in
the airboat `WaterField`. If a template-spawned airboat hull is embedded in
brush geometry at its spawn point, the vehicle runtime searches outward for
the nearest clear water surface and relocates it there (with a console log).

## Limitations

- `AddOutput` supports output connections, not arbitrary keyvalue edits
  (`"key value"` pairs) or entity deletion.
- `Kill` on `point_template`/`env_entity_maker` stops future spawns but does
  not delete already-spawned clones or latent source records; generic
  `Kill`/`Remove` on arbitrary cloned entities is not implemented.
- `ForceSpawnAtPosition` without explicit angles reuses the maker's angles;
  relative rotation of a relocated group is component-wise angle addition
  (no wraparound normalization).
- Post-spawn direction/speed variance keys on `env_entity_maker` are not
  applied; spawned entities keep their authored angles.
- The app bridge preloads content models for template sources at map load;
  spawning a non-map template entity whose model was never present in the
  map lump will use the placeholder/fallback model path.
- Existing app map-load coverage of template source entities (NPCs,
  interactables, dynamic renders) is preserved from earlier waves, so a
  `ForceSpawn` adds live clones alongside those authored source records
  (vehicles replace the source fallback). Keep this in mind when counting
  map entities after a spawn.
