# Levels as data

Status: implemented. Step 2 of the level pipeline plan (cache and background loading, levels as
data, editor, vertical slice, rollout, profiling). It removes the hardcoded levels; the cache, the
editor and the content work come in their own steps. Where the implementation differs from this
proposal, see "As built" at the end.

## The problem

- `Level` is a closed enum. A level is added in `level.hpp`, `World` (eight `switch`es: spawn,
  falling off, terrain, course, draws, water, ...), `Session` and the level menu.
- Levels are C++: the meadow and the Parkour arena call `addBlock`/`addColumn`/`MeshBuilder`
  directly; Cloudbreak and Golden Hour are 600-line builders that produce a `CourseLayout`.
- All levels are built at start-up into one Jolt world, 600-1600 m apart (`kArenaOrigin`,
  `TerrainSettings::center`). Only Golden Hour loads and unloads, through special-case code.
- Level rules are code: falling off is a different formula per level, sun stages and cloud
  layers live in `CourseLayout`, dev teleports (`landmark`, `testBed`, `parkour`) are members.

## Goals

- A level is a folder of data. Adding one touches no C++.
- One level is loaded at a time, at its own origin. Leaving it frees its GPU resources and
  physics bodies.
- Every current level loads from data and looks and plays the same as before (checked with
  captures and the autopilot), after which the C++ builders are deleted.
- The format is what the editor (step 3) reads and writes. It doesn't depend on the editor.

Not in this step: the mesh cache and background loading (step 1), the editor, new content,
streaming, ECS.

## Files

```
assets/levels/index.json              the levels, in menu order
assets/levels/<id>/level.json         one level
assets/library.json                   assets by id: models, texture sets, materials
```

`index.json`:

```json
{ "version": 1, "start": "meadow",
  "levels": [ { "id": "meadow", "name": "Meadow", "description": "Rolling hills, ..." }, ... ] }
```

`level.json` (abridged):

```json
{
  "version": 1,
  "environment": {
    "terrain": { "hillHeight": 10, "hillScale": 200, "rimHeight": 45, "seed": 101,
                 "lake": { "center": [0, -90], "radius": 28 },
                 "ground": "forest_ground_04", "groundTile": 4, "grass": true },
    "sun": { "azimuth": 235, "elevations": [40, 30, 18, 8] },
    "clouds": { "altitude": 120, "thickness": 60, "scale": 0.3, "coverage": 0.5 },
    "fog": 0.0004
  },
  "spawn": { "position": [0, 2, -40], "yaw": 180 },
  "rules": {
    "killHeight": -25,
    "killVolumes": [ { "min": [18, -200, -100], "max": [200, -110, 300] } ],
    "groundIsOutFromCheckpoint": 3
  },
  "objects": [
    { "id": 17, "type": "box", "position": [0, 1, 4], "rotation": [0, 0, 0, 1],
      "size": [5, 2, 4], "material": "painted_teal", "chamfer": 0.05, "collision": "shape" },
    { "id": 18, "type": "model", "asset": "rock_moss_02", "position": [3, 0, 9], "yaw": 1.2,
      "scale": 1.5, "collision": "mesh" },
    { "id": 19, "type": "checkpoint", "min": [-3, 0, 60], "max": [3, 3.5, 64],
      "name": "Lakeshore", "yaw": 180, "pad": true },
    { "id": 20, "type": "mirror", "position": [-3, 1.3, 1.5], "halfSize": [0.84, 1.19] },
    { "id": 21, "type": "ball", "position": [3, 1, -1.5], "color": [0.85, 0.35, 0.3] },
    { "id": 22, "type": "marker", "name": "testBed", "position": [0, 0, 9] }
  ]
}
```

- **Object types** are a closed set in C++, each with its own fields: `box`, `cylinder`,
  `column`, `wedge` (surf ramps), `model`, `builtin`, `checkpoint`, `mirror`, `ball`, `marker`.
  A new type is a new struct and a loader case; existing levels are untouched.
- **`id`**: unique within the level and never reused. The editor's selection and undo use it;
  a future streaming split can use it too.
- **`collision`**: `none`, `shape` (the primitive itself), `mesh` (a model's triangles) or
  `hull`. Surface tags (`wallrun`, `grab`, `surf`) are added once the player reads them.
- **Materials** are named in the library: a colour, PBR values and optionally a texture set with
  its tiling. Levels never name texture paths.
- **`builtin`** objects are meshes made in C++ and registered by id (`tea_table`, `tea_chair`,
  `test_bed`, `color_checker`). The geometry stays in code; where it stands is data. This
  avoids converting procedural props to glTF now.
- **Checkpoints** are in course order. Their order in the file is their order on the course.
- **Markers** are named points: dev teleports, and later camera targets.
- **`version`**: the loader migrates older versions on load, so old files keep working.

`library.json`:

```json
{ "version": 1,
  "textureSets": { "forest_ground_04": "downloaded/polyhaven/forest_ground_04" },
  "models": { "rock_moss_02": { "file": "downloaded/polyhaven/rock_moss_set_02/....gltf",
                                "part": "rock_moss_set_02_a" } },
  "materials": { "painted_teal": { "color": [0.45, 0.72, 0.76], "roughness": 0.5 },
                 "ruin_stone": { "textureSet": "castle_wall_slates", "tile": 2 } } }
```

## Code

```
src/level/level_desc.hpp/.cpp      LevelDesc: the parsed file (plain structs, no GPU or physics)
src/level/level_io.hpp/.cpp        read (simdjson) and write LevelDesc; version migration
src/level/asset_library.hpp/.cpp   library.json; resolves ids, loads each model and texture once
src/level/level_runtime.hpp/.cpp   a loaded level: its meshes, bodies and rules
src/level/builtin_meshes.hpp/.cpp  the C++-made props, by id
```

- **`LevelDesc`** is the single representation of a level: the loader produces it, the editor
  edits it, the writer saves it. Nothing else reads JSON.
- **`LevelRuntime`** is built from a `LevelDesc` and owns everything the level creates: a
  `gfx::ResourceScope` and its physics bodies. Destroying it releases both, which replaces
  `loadGoldenHour`/`unloadGoldenHour` and `d_recordBodies`. It answers what `World` answers
  today through `switch`es: `spawn()`, `restartPoint()`, `reachCheckpoint()`, `fellOff()`,
  `sun()`, `clouds()`, `fog()`, `lake()`, `terrain()`, `marker(name)`, `collectDraws()`.
  Code outside `src/level/` sees only this interface, so its storage (plain vectors now) can
  later become an ECS without touching callers.
- **Drawing**: primitives are merged into one mesh per material, as `addCourse` merges zones
  now. The editor rebuilds only the merged mesh an edit touches. At this scale (a few hundred
  objects) that is cheap.
- **Physics**: one `Physics` for the game, as now. The player's `CharacterVirtual` stays; only
  the level's static and dynamic bodies come and go with the `LevelRuntime`. A separate Jolt
  world per level would mean recreating the player for nothing.
- **`World`** shrinks to what isn't a level: the ball gun's shots, water forces and the current
  `LevelRuntime`. `Level` and `kLevels` disappear; levels are `std::string` ids from
  `index.json`, and the level menu lists them.
- **Origins**: every level is built around (0, 0, 0). `kArenaOrigin`,
  `TerrainSettings::center` and the 1600 m offsets go.
- **Hot reload**: in dev mode, a changed `level.json` (by modification time, as the shaders do)
  rebuilds the level and keeps the player where they stand.
- **JSON writing**: a small writer of our own (objects, arrays, numbers, strings, with fixed
  formatting for stable diffs), next to the existing simdjson reading. That avoids a dependency
  for about 150 lines; glaze would be the alternative if the format grows.

## Migration

1. `grphx --export-level <id>` writes the current C++-built level to `level.json`.
   Cloudbreak and Golden Hour already produce a `CourseLayout`, so their export is direct.
   The Parkour arena's `addBlock`/`addColumn`/`addRamp` calls become box and wedge objects. The
   meadow's tea set, mirror frame, test bed and balls become `builtin`, `mirror` and `ball`
   objects; its seeded rocks are written out as placed objects.
2. Load all four levels from data. Compare against the old build: `--capture` at every
   checkpoint, and `--autopilot` runs. Check spawn, checkpoints, falling off, sun stages, lake,
   grass and mirror.
3. Delete the builders (`cloudbreak_course`, `golden_hour_course`, `World::build*`),
   `CourseLayout`, `CourseBuilder` and `level.hpp`. Update `docs/engine/11-gameplay.md` and
   `01-overview.md`.

Each step builds, passes the validation run and is committed on its own.

## What it costs and loses

- **The generators.** The builders placed things procedurally (stairs, slab rows, terrain-
  following columns). The export writes their results, so a moved stair is many objects until
  the editor's generators (step 3) exist. That is acceptable because levels 3 and 4 are rebuilt
  in step 4.
- **Terrain-relative placement.** Objects stop following the terrain: changing a terrain
  setting can leave objects floating. The editor gets a "drop to ground" command.
- **Size.** Golden Hour exports a few hundred objects, about 100 KB of JSON. That is fine to
  read and to diff.

## Open questions

1. **Meadow:** treated here as a level like the others, which is the simplest choice. If it
   should be a hub that levels are entered from, that changes travel and spawn only.
2. **Terrain:** kept as procedural settings in the file for now. A heightmap asset can be
   added as a second terrain kind when a level needs hand-shaped ground.
3. **Dev teleports** (keys for the landmark, test bed and parkour walls) become markers in the
   meadow. They work only where those markers exist.

## As built

- **Finishes are inline.** Objects carry their colour and PBR values (`finish`) instead of naming
  a material in the library. The exported levels use dozens of colour and finish combinations,
  and inventing names for them would have been noise. Named materials come with the material
  library in the content step; the library already resolves texture sets and models by id.
- **Regions, not zones.** Primitives merge into one mesh per 64 m region and texture set, chosen
  automatically. The old builders' hand-assigned zones are gone from the data.
- **The spawn has a yaw**, and restarting from any checkpoint turns the camera along the route,
  in every level with checkpoints (before, only the course levels did). The arena's checkpoints
  got the headings of their branches: +z for the main course, +x for the surf course, -x for the
  hard course.
- **The export was one-off.** A temporary `--export-levels` option wrote the files from the old
  builders, and was deleted with them. Compared with captures of the old build at every checkpoint
  of every level, the meadow is pixel-identical. In the other levels, texture offsets and grass
  patterns moved, because both are seeded by world position and the levels now lie at the
  origin; geometry, checkpoints, sun stages, mirrors and lakes match.
- **Physics stays one world**, as proposed: a level's bodies are removed with it.
