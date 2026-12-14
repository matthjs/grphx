# Handoff: level pipeline work (2026-12-14)

Read this whole file before doing anything. Then read `AGENTS.md` (code rules, strict).

## Rules for you

1. **Do not write code until the user approves a design.** The user decides; you propose.
2. **Do not commit or push** unless the user asks. Work happens on branch `dev`.
3. Keep answers short and correct. The user is a master's student in AI with some graphics and
   C++ experience. Do not overexplain.
4. When you change code, before saying it is done:
   - build: `cmake --build --preset macos-debug` (warnings are errors)
   - format: `tools/format.sh`
   - lint: `tools/tidy.sh` (must report nothing for `src/`)
   - run: `./build/macos-debug/grphx --validation --autopilot --frames 600` (0 validation errors)
5. Test windows: add `--display 2` (it falls back to the main display). Never take mouse focus.
6. Report results honestly. If something was not tested, say so.

## The project

grphx: a third-person movement game (run, jump, wall run, ledge grab, surf) and a graphics
playground. C++23, Vulkan 1.4, Slang shaders, Jolt Physics, Dear ImGui, fastgltf, simdjson.
macOS (MoltenVK), Windows and Linux must all keep working.

There are four levels: `meadow`, `parkour`, `cloudbreak`, `goldenhour`. Start one with
`grphx --level <id>`, and at a checkpoint with `--checkpoint <n>`.

## Why this work started

The user was unhappy that:
- levels were hardcoded C++ (an enum, world offsets, 600-line builder functions), so adding or
  changing a level needed code;
- levels 3 (Cloudbreak) and 4 (Golden Hour) look bad: flat coloured boxes, mixed art styles,
  no art direction;
- Golden Hour loads slowly (3.4 s release, 19 s debug: mesh simplification on every load).

Performance was measured: all levels run above 60 FPS on the user's M5 Pro; Golden Hour has GPU
spikes (p99 about 10 ms). Profiling was deliberately postponed until after the content rebuild.

## Done (uncommitted, in the working tree)

**Levels are data.** Design and "as built" notes: `docs/plans/levels-as-data.md`.

- Each level is `assets/levels/<id>/level.json`; `assets/levels/index.json` lists them;
  `assets/library.json` maps asset ids to files.
- New module `src/level/`:
  - `level_desc.hpp`: `LevelDesc`, `LevelObject` (types: box, cylinder, column, wedge, model,
    builtin, checkpoint, mirror, ball, marker), environment, rules.
  - `level_io.*`: read and write level files (format version 1). `json_reader.*`,
    `json_writer.*`: small helpers over simdjson and a stable-diff writer.
  - `asset_library.*`: id to file.
  - `builtin_props.*`: props whose meshes are made in C++ (tea set, mirror frame, test sphere,
    colour checker, meadow rocks).
  - `level_runtime.*`: `LevelRuntime`, one loaded level. Owns its meshes, textures and physics
    bodies, frees them when destroyed. Answers spawn, checkpoints, falling off, sun, lake.
- `src/world/world.*` now only holds the current `LevelRuntime` plus the ball gun.
- The old C++ builders, `CourseLayout`, `CourseBuilder` and the `Level` enum are deleted.
- Hot reload: a changed `level.json` reloads while the game runs (a broken file logs an error and
  keeps the level).
- Release packages install the level files (`cmake/Package.cmake`; not tested by building a
  package).
- Verified: build, format, clang-tidy, validation run on all four levels; the meadow renders
  pixel-identical to before; other levels match except texture offsets and grass patterns.

## Agreed plan (order may still change, see "Open" below)

1. Levels as data. **Done.**
2. Level editor. Not started.
3. Mesh/LOD cache keyed by file hash, plus background loading (fixes the Golden Hour stall).
4. Vertical slice: one Cloudbreak zone, greyboxed with movement metrics, played until it flows,
   then given art.
5. Roll out to the rest of Cloudbreak and Golden Hour.
6. Profile levels 3 and 4.

Deliberately not built (too big for levels of about 250 objects): ECS/EnTT, region streaming,
GUIDs, a packed cooker, nested prefabs, instancing. The code keeps seams for them (callers only
see `LevelRuntime`; assets go through the library; files have a `version`).

## Open: the editor design is being rethought

`docs/plans/level-editor.md` is a first editor design: an object-placement editor inside the game
(F6), with gizmo, undo by snapshots, generators (stairs, row, ring, scatter), templates and
movement metrics (jump arcs from the player's tuning). **It is not approved and is probably
outdated.**

The user's latest direction:
- Designing environments must be very easy: **define the rough shape, then style it** to add
  detail.
- **Separate the editor from the game**, but keep instant play-testing.

The last proposal (not yet answered by the user):
- Three layers:
  1. **Shape:** blockout volumes, splines and terrain shape, sized by movement metrics.
     Collision comes only from this layer.
  2. **Style:** each shape names a style ("ruined sandstone", "marble hall"); rules generate the
     visual detail (world-aligned/triplanar materials, edge trims, scattered rocks and foliage),
     regenerated when the shape changes, not saved.
  3. **Hand-placed touches:** props, exclusion areas, overrides.
- A separate `grphx-editor` program from the same engine code, with a Play button that runs the
  game inside it from the camera, Esc back to editing.
- Build the style system in this order: materials on blockout (triplanar, edge wear, decals);
  scatter rules; edge/spline rules; snapping modular kits (hardest, only if needed).
- References: Tiny Glade, Townscaper, Unreal PCG, Houdini Engine, ProBuilder blockouts.

Two questions are waiting for the user:
1. Is Tiny Glade's feel (draw a rough shape, get detail immediately) the target?
2. Should styles aim at the meadow's stylized look or photoreal like Golden Hour?

Also discussed, not decided: importing existing environments (glTF scenes, e.g. from Kenney,
Quaternius or Poly Haven, all CC0) with a `--import-scene` tool that turns glTF nodes into
level objects. Today's loader simplifies every model to 25,000 triangles
(`kTriangleBudget` in `src/world/static_model.cpp`), which would crush a whole environment.

## Your next step

1. Wait for the user's answers to the two questions.
2. Then rewrite `docs/plans/level-editor.md` around shape, style and touches, as a separate
   program with in-editor play. Keep it short. Ask the user to review it.
3. Only after approval, implement milestone by milestone.

The user may also ask to commit the levels-as-data work first. If so: stage it (including
`assets/levels/`, `assets/library.json`, `docs/plans/`, `src/level/`, but not `.claude/`), use a
plain descriptive message, commit to `dev`, and do not push unless asked.

## Useful files

- `AGENTS.md`: code rules. `docs/engine/11-gameplay.md`: levels and movement.
- `src/game/player.hpp`: movement tuning (jump speed, wall run, ledge reach).
- `src/world/static_model.cpp`: glTF loading, LODs, triangle budget.
- `src/app/session.cpp`: game loop, input, level travel, hot reload polling.
