# Level editor

Status: proposal, for review. Step 3 of the level pipeline plan, done before the mesh cache. It
builds on the level files (`docs/plans/levels-as-data.md`): the editor edits a `LevelDesc`,
saves it with `writeLevel`, and the level on screen follows.

## What it is for

Making a level for a movement game is a loop: place a jump, try it, adjust it. The editor has to
make that loop take seconds. Placement, play-testing and reading the movement limits all happen
in the running game, with the real renderer. It is not a general-purpose scene editor.

Not in this step: terrain sculpting (terrain stays procedural settings), painting foliage,
nested templates, editing several levels at once, collaborative editing.

## Using it

- **F6** switches between edit mode and play. Edit mode is part of dev mode, never in release
  packages (`GRPHX_PORTABLE` builds leave it out).
- **Camera:** in edit mode the fly camera, starting where the player camera was. It moves only
  while the right mouse button is held (look with the mouse, WASD to move, Shift faster), as in
  most editors, so the letter keys are free for the editor otherwise. F frames the selection.
- **Selecting:** click an object in the viewport; Shift+click adds or removes; click empty space
  to deselect. The selection is outlined, and listed in the outliner.
- **Moving:** a gizmo on the selection (ImGuizmo): W move, E rotate, R scale; Q toggles world
  and local axes. Snapping is on by default (grid 0.25 m, 15 degrees), Ctrl turns it off while
  held. G drops the selection onto whatever is below it.
- **Editing:** Ctrl+D duplicates, Delete deletes, Ctrl+Z / Ctrl+Shift+Z undo and redo, Ctrl+S
  saves. Unsaved changes show in the title of the editor panel; switching level asks first.
- **Play:** F6 drops the player at the camera's feet (Shift+F6 at the spawn, or at a selected
  checkpoint) with the edited level; F6 again returns to edit mode where the camera was. Play
  uses the edited level whether or not it is saved.

## Panels

ImGui windows, like the dev UI:

- **Outliner:** every object by type and name, filterable; checkpoints in course order, with
  buttons to move one earlier or later. Clicking selects.
- **Inspector:** the selected object's fields, per type (size, colour, finish, texture, asset,
  collision, a checkpoint's name and heading). With several objects selected, a field shows and
  edits all of them when they share a type.
- **Palette:** what can be placed: primitives, the metrics kit, models and texture sets from the
  library, builtin props, generators, templates, checkpoints, markers, mirrors, balls. Picking an
  entry places it in front of the camera, on the ground below, and selects it.
- **Level settings:** environment (terrain settings, ground texture, grass, sun per checkpoint,
  clouds, haze), spawn and rules (kill height, kill volumes, where the ground goes out of bounds).

## How edits reach the screen

The editor owns a working copy of the level's `LevelDesc`. Every edit is a function that takes
the description and changes it. The level on screen is brought up to date from the description,
never changed directly.

**Updating instead of rebuilding.** Rebuilding the whole level after every edit takes seconds in
Golden Hour (models, textures). `LevelRuntime` gets `sync(LevelDesc const &next)`: it compares
objects by id with the description it was built from and rebuilds only what changed:

- a primitive's region mesh (64 m region and texture set) and the bodies of the changed objects;
- a model's or builtin's instance (a transform; the asset itself is already loaded);
- terrain, sun, clouds and the rest only when the environment changed.

Each object's bodies are kept per id, so a changed object's bodies are replaced alone.

**Dragging.** While the gizmo drags, rebuilding region meshes each frame is too slow. Selected
primitives are therefore taken out of their region meshes into a mesh of their own, drawn with
the drag's transform; their physics bodies move with `SetPositionAndRotation`. On release the
edit is committed and the region meshes are synced. Models and builtins only change a transform.

**Hot reload** stays: a file changed outside the editor reloads as now. The editor's own save
updates the stored modification time, so saving doesn't reload. If the file changes while there
are unsaved edits, the editor asks which version to keep.

## Undo

Undo keeps whole snapshots of the `LevelDesc`, one per committed edit (a drag is one edit, from
press to release), up to 200. A level is a few hundred objects, so a snapshot is a few hundred
kilobytes at most; restoring one is `sync` like any other edit. Snapshots can't get out of step
with the data, unlike a command per kind of edit, which every new feature would have to extend.

## Picking

Clicking casts a ray from the camera through the cursor and tests it against every object's
shape on the CPU: boxes and wedges as oriented boxes or hulls, cylinders and columns as
cylinders, models and builtins by their mesh bounds then their triangles, checkpoints, mirrors
and markers by their boxes or icons. Testing the shapes, rather than the physics bodies, also
finds objects without collision (decoration, foliage, checkpoints). At a few hundred objects a
linear test is fast enough; a bounding volume tree can come later.

## Ids

Ids must never be reused, but with only the objects in the file, deleting the highest id and
adding an object would reuse it. The file gets a `nextId` (format version 2); reading a version-1
file sets it to one past the highest id. Duplicates and new objects take ids from it.

## Generators

Many pieces follow a rule: a flight of stairs, a row of columns, rocks scattered over an area.
Placing them one by one is what made the old builders C++. A generator is an object that holds
the rule; its pieces are made from it when the level loads and aren't saved.

```json
{ "id": 40, "type": "generator", "generator": "stairs",
  "position": [0, 0, 12], "rotation": [0, 0.38, 0, 0.92],
  "steps": 12, "rise": 0.25, "run": 0.4, "width": 3,
  "color": [0.6, 0.55, 0.5], "texture": "monastery_stone_floor" }
```

- **Kinds** (each one C++ function from parameters to objects): `stairs` (steps, rise, run,
  width), `row` (a template or primitive repeated `count` times `spacing` apart, optionally
  alternating sides), `ring` (around a circle), `scatter` (models from a list over a rectangle,
  `count` of them, seeded, dropped onto the ground, random yaw and scale range).
- **Editing:** the generator is selected and moved as one object; its parameters are in the
  inspector and the pieces follow at once. Its pieces can't be selected one by one.
- **Bake** turns a generator into loose objects (with new ids) for hand-adjusting.
- **Ids** of pieces are derived from the generator's id and their index, in a range the file
  never uses, so picking and syncing work on them too.

## Templates

A template is a group of objects saved once and placed many times: an archway, a checkpoint
platform with its pad, a column with its base.

- Stored as `assets/templates/<name>.json`: a list of objects around an origin, the same format
  as a level's objects.
- Placed as an object of type `template` (`asset` names it) with a transform. Its objects are
  expanded when the level loads, transformed, and aren't saved in the level.
- **Edit template** opens it on its own, at the origin; saving updates every instance in every
  level. Templates may contain generators, but not other templates (no nesting yet).
- **Make template** turns the selection into a new template and replaces it with one instance.

## Movement metrics

The levels have to fit what the player can do: today the pieces are sized by eye.

- **One source of the limits:** a function in `game/` that predicts the player's jump from the
  tuning (`PlayerTuning`), with the same gravity rules the player uses (rise, apex and fall
  gravity, held jump, double jump). The editor and the player share it, so the overlay can't
  drift from the movement. From it: the furthest gap at walking, running and sprinting speed,
  with and without the double jump, and the highest step; with the ledge values
  (`mantleHeight`, `hangReach`) and the wall-run values (`wallRunMinSpeed`, `wallRunDuration`).
- **Metrics kit:** palette entries sized from those limits: a step the player vaults
  (mantle height), a ledge to hang from (hang reach), gaps at the running and sprinting limits,
  a wall as long as the longest wall run, a surf wedge at the steepness that is surfed. Changing
  the tuning changes the kit.
- **Reach overlay:** for the selected object, drawn over the scene: the jump arcs from its top
  edge at each speed, and the band of heights the hands reach from its top. A gap too wide to
  jump shows red along the arc that falls short.
- Overlays are lines drawn with ImGui's background draw list, projected from 3D; the renderer
  needs nothing new.

## Code

```
src/editor/editor.hpp/.cpp          mode, selection, input, panels; owns the working LevelDesc
src/editor/edit_history.hpp/.cpp    undo and redo snapshots
src/editor/picking.hpp/.cpp         ray against object shapes
src/editor/gizmo.hpp/.cpp           ImGuizmo with snapping
src/editor/overlays.hpp/.cpp        outlines, checkpoint boxes, markers, reach arcs
src/level/generators.hpp/.cpp       generator kinds: parameters -> objects
src/level/templates.hpp/.cpp        reading templates, expanding instances
src/game/jump_prediction.hpp/.cpp   the player's reach, from the tuning
```

`LevelRuntime` gains `sync` and per-object bodies and instances. `World` gains a way to hand the
editor's description to the level. `Session` routes input to the editor in edit mode. New
dependency: ImGuizmo (FetchContent), which draws through Dear ImGui and works on every platform.

## Milestones

Each ends with a working editor and is committed on its own.

1. **Core:** edit mode and camera, picking, selection and outline, inspector, gizmo with snapping,
   undo, save, `LevelRuntime::sync` with dragging, `nextId`.
2. **Building:** palette, duplicate, delete, drop to ground, outliner, checkpoints and markers,
   level settings, play from the camera.
3. **Generators and templates**, with bake and make-template.
4. **Movement metrics:** jump prediction, the kit, the reach overlay.

After 1 and 2, building a level no longer needs a text editor. After 3, building one no longer
needs code. 4 is what makes the vertical slice possible.

## Open questions

1. **F6** for edit mode: F1 to F5, F11 and F12 are taken. Another key if you prefer.
2. **Templates editing every level at once** is what makes them useful, and also means a change
   can break a level you aren't looking at. The alternative is copying a template into the level
   when placed. Proposed: shared.
3. **The exported levels stay loose objects.** Turning Golden Hour's stairs back into generators
   by hand isn't worth it, because levels 3 and 4 are rebuilt in the vertical slice.
