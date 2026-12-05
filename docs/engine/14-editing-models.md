# 14 Editing models

How to change a character model (VRM, glTF, GLB): look inside it, change it, look at the result.
Every step is a command, and every result is text or an image, so you can do the whole loop
without opening the game or Blender. Read this before you change a model.

Models and overrides that must not be published go in `assets/private/`, or are named
`*.private.*`. Both are git-ignored.

## 14.1 The loop

1. **Look inside it:**

   ```sh
   build/windows-debug/grphx.exe --inspect-model Foo     # a path, or the start of a file name
   ```

   This needs no window. It prints:
   - the humanoid bones, and any required ones that are missing
   - every mesh with its vertices, triangles, materials and blend shapes
   - the materials, with their alpha mode, colour, texture and shader
   - the textures, with size and file size
   - the spring chains, classified as upper- or lower-body tissue, hair or cloth, with their joints and hit radius
   - the expressions
   - whether an override file exists, and hints (heavy meshes, oversized textures)

   Use these names in the next step.
2. **Look at it:**

   ```sh
   build/windows-debug/grphx.exe --character Foo --model-sheet .cache/sheets/foo.png --display 2
   ```

   This saves one image, then quits (about 10 s). The top row shows the character standing, from
   the front, three-quarter, side and back. The bottom row shows the head from the same sides.
   Only the ground and the character are drawn. `--character` takes the name the level menu
   shows, so a variant (14.2) is `"Foo Red"`. `--sheet-zoom 3` frames three times as close,
   around the hips, for clothes and how they sit on the body.
3. **Change it**, with the first of these that can do the job:
   - **An override file** (14.2) changes the model as the game loads it: hide meshes, recolour,
     swap textures, scale bones, tune the hair. The model file stays untouched, and nothing needs
     rebuilding. It also adds variants.
   - **Blender** (14.3) edits the model file itself: delete or join meshes, cut away part of a
     mesh, reduce triangles, remove blend shapes, change textures, or anything a Blender Python
     script can do. It writes a new model file.
4. **Check it:**

   ```sh
   build/windows-debug/grphx.exe --check-model Foo
   ```

   This needs no window and takes a few seconds. It checks the model and each of its variants,
   then plays the game's movement clips and every emote on it, with the emotes' contacts. It
   prints problems and notes, and exits with 1 when it finds a problem (14.4). `--check-model all`
   checks every model and ends with a table of problems per character and clip, which shows the
   emotes a character doesn't suit.
5. **Look again** (steps 1, 2 and 4). Then play it: press L for the level menu, which lists the
   characters.

The game reads models and override files at startup, and when you pick a character.

## 14.2 Override files

For explicit garment fitting, set `"skinMaterial": "BodySkin"` to the material of one
visible body primitive. A material override such as
`"materials": {"LeftSleeve": {"skinRegion": "leftUpperArm"}}` restricts its tissue-weight
transfer, size morph and clearance samples to that humanoid region. Regions use the dominant
skin weight and its closest humanoid ancestor. A sleeve spanning several regions can be split
into material sections. Use `"skinRegion": "none"` to keep authored weights and skip fitting.
These sections also skip automatic outer-layer weight transfer. Unspecified sections keep
automatic fitting. Use the mesh and material list from `--inspect-model` for names.

To see what each garment binds to, add `--show-bindings` to a model sheet (`--character Foo
--show-bindings --model-sheet foo.png`). Skin takes the colour of its humanoid region, clothing
the colour of the region it samples, darker where it is too far from the skin to follow it. Grey
marks vertices nothing binds: hair, `"skinRegion": "none"`, or a model without skin. The log lists
each colour with its region, so a sleeve that picked up torso weights stands out.

Put the file next to the model, named after it plus `.json`: `Foo.vrm` reads `Foo.vrm.json`.

```json
{
    "hide": ["Hat", "Glasses_material"],
    "materials": {
        "Hair": {"tint": [1.0, 0.5, 0.6]},
        "Eyes": {"texture": "eyes_green.png"},
        "Shirt": {"color": [0.2, 0.3, 0.8], "texture": false}
    },
    "images": {"Body_texture": "body_tan.png"},
    "bones": {"head": {"scale": 1.1}, "leftUpperArm": {"scale": [1, 1.2, 1]}},
    "springs": [{"match": "hair", "stiffness": 0.6, "drag": 1.2}],
    "emotes": {"Sitting": {"armSpread": 10, "legSpread": -5}},
    "variants": {
        "Red": {"materials": {"Shirt": {"tint": [1.0, 0.3, 0.3]}}},
        "No hat": {"hide": ["Hat"]}
    }
}
```

| Key | Meaning |
| --- | --- |
| `hide` | Names of mesh nodes, meshes or materials. Their triangles are left out. |
| `materials` | Per material name: `color` replaces the base colour, `tint` multiplies it, `texture` replaces the base colour texture with a PNG (`false` drops it), `cutoff` sets the alpha test threshold (0 is opaque) |
| `images` | Per image name (or index): a PNG that replaces it, for every material that uses it |
| `bones` | Per humanoid bone (`head`, `leftUpperArm`, ...) or node name: `scale`, a number or `[x, y, z]`. It scales everything the bone carries. |
| `springs` | Tunes the spring chains with a joint whose name contains `match` (empty: all). `stiffness`, `drag` and `gravity` multiply the model's values. |
| `emotes` | Per emote name: how this character plays it. `armSpread` and `legSpread` turn the upper arms or legs apart by that many degrees (below 0: together). `"contacts": false` turns the emote's contacts off for this character. Use it only where contacts don't fix an emote (chapter 13.6). |
| `variants` | Named sets of the keys above, applied on top. Each one is a separate character, "Foo Red". `hide` and `springs` add to the top level's; the others replace entries by name. |
| `comment` | Free text, ignored |

- Names are the ones `--inspect-model` prints. Colours are linear RGB(A) from 0 to 1.
- A tint can't lighten a dark texture: black hair stays black. To change it, replace the
  texture, or drop it with `"texture": false` and set a `color`.
- PNG paths are relative to the override file.
- Mistakes are warnings in the output. Look for lines naming the `.json` file: an unknown key, a
  bad value, or a name that matches nothing in the model.
- The overrides change only how the game shows the model. To change the file itself, for another
  program or to share it, use Blender.

## 14.3 Editing in Blender

`tools/blender_vrm.py` runs Blender without a window, with the VRM add-on, so a model can be
edited from the command line:

```sh
python tools/blender_vrm.py assets/private/Foo.vrm --list
python tools/blender_vrm.py assets/private/Foo.vrm assets/private/foo_short.private.vrm --ops edits.json
python tools/blender_vrm.py assets/private/Foo.vrm assets/private/foo_custom.private.vrm --script edit.py
```

`--list` prints the meshes, materials, textures and blend shapes as Blender names them. These are
usually the names `--inspect-model` prints. It never writes over the input.

`edits.json` is a list of operations, applied in order. Names accept wildcards (`"Hair*"`):

| Operation | Keys | Does |
| --- | --- | --- |
| `delete` | `objects` | Removes whole meshes |
| `delete_material_faces` | `objects`, `materials` | Cuts away the parts of those meshes that use the materials, for example one garment of a combined body mesh |
| `join` | `objects` | Merges meshes into the first one |
| `decimate` | `objects`, `ratio` | Reduces triangles to that fraction. Not for meshes with blend shapes, which it would destroy. |
| `delete_shape_keys` | `objects`, `keys` | Removes blend shapes |
| `replace_image` | `image`, `file` | Replaces a texture with a PNG and packs it into the file |
| `set_material_color` | `materials`, `color` | Sets the base colour, including the VRM (MToon) colour |
| `script` | `file` | Runs a Blender Python script, with `bpy` and `objects` (by name) defined |

```json
[
    {"op": "delete", "objects": ["Hat"]},
    {"op": "delete_material_faces", "objects": ["Body"], "materials": ["Socks"]},
    {"op": "set_material_color", "materials": ["Shirt"], "color": [0.4, 0.6, 1.0]}
]
```

- File paths are relative to the edits file.
- For anything the operations don't cover, such as sculpting, new geometry, UV changes or
  rigging, write a script against the Blender Python API (`bpy`).
- Output to `.vrm` keeps the humanoid bones, spring bones, expressions and licence, and the tool
  prints the chains it kept (the soft tissue physics). Output to `.glb` drops the VRM data,
  including them, and the tool says so.
- Removing clothes keeps the soft-tissue physics, which live on the bones, not on the garment
  mesh: check the printed chains, or run `--check-model`, for the upper- and lower-body tissue
  size — joints, rest length and hit radius — and make sure the body underneath still reads the
  same.
- Export can rename meshes and materials slightly. Run `--inspect-model` on the result before you
  write overrides for it.
- An edit takes 5 to 10 s.

**Setup:**

1. Install Blender 4.2 or later.
2. Install the VRM add-on (MIT licence). Download `VRM_Addon_for_Blender-Extension-*.zip` from
   its GitHub releases (saturday06/VRM-Addon-for-Blender), then run:

   ```sh
   blender -c extension install-file -r user_default --enable VRM_Addon_for_Blender-Extension-*.zip
   ```

The tool finds Blender through the `BLENDER` environment variable, then on `PATH`, then in the
usual install folders. `--blender <exe>` overrides all three.

## 14.4 What the check reports, and fixes

The check measures the model as the game shows it: fitted to 1.6 m, with its overrides, posed by
the game's retargeting, with hair and cloth simulated. Whether it looks right is the model sheet's
job.

| Finding | Usual cause | Fix |
| --- | --- | --- |
| vertices have no bone weights | a mesh that isn't skinned to the armature | Skin it in Blender, or hide it |
| bone weights don't add up to 1 | weights edited by hand or a bad export | Normalise all weights in Blender (Weights > Normalize All) |
| a humanoid bone is not below another | the VRM bone table maps the wrong nodes | Fix the humanoid mapping in Blender (VRM add-on, Humanoid panel) |
| the left hand ends up on the character's right | left and right swapped in the bone table | As above |
| the game can't animate it | required humanoid bones missing | Map them in Blender |
| no blink / the blink barely moves / no mouth-open | missing or empty expressions | Add the `blink` and `aa` expressions (VRM add-on) |
| over the triangle or texture budget | a heavy model | Blender `decimate` (not on meshes with blend shapes), smaller textures |
| skin between two bones stretches | vertices weighted to bones far apart, or a seam that tears in that pose | Fix the weights around the named bones. If it only happens in one emote's extreme pose, it may be acceptable. |
| the mesh goes into the ground | long hair, a cape or a skirt reaching the floor, or feet below their bones. Depth that the clip itself causes (the mannequin's) is subtracted. | Shorten or stiffen the part (`springs` override), or accept it for sitting and lying emotes |
| hair or cloth sinks into a body collider | a chain too soft for the motion, or colliders too small | `springs` override with more `stiffness` or `drag` |
| a spring joint keeps moving while standing still | jitter in the hair simulation | More `drag` for that chain |
| the spring simulation blows up | broken spring settings in the file | Lower `stiffness` and `gravity`, or check the chain in Blender |

Normal skin stretching at bending joints (armpits, hips, neck) isn't reported. The notes give the size, the texture memory, the height of the hips and the head bone, and each
soft tissue chain's joints, rest length and hit radius.

## 14.5 Where it lives

| What | Where |
| --- | --- |
| Model report (`--inspect-model`) | `src/anim/model_report.*`, run from `src/main.cpp` |
| Override files: reading | `src/anim/model_overrides.*` |
| Override files: applying (hide, materials, images, bones, springs) | `loadRig` and the helpers above it in `src/anim/animation.cpp` |
| Variants as characters | `findCharacters` in `src/app.cpp` |
| Model check (`--check-model`) | `src/anim/model_check.*`, run from `src/main.cpp` |
| Model sheet (`--model-sheet`) | `src/dev/contact_sheet.*` (`SheetKind::Model`), used from `src/app.cpp` |
| Blender tool | `tools/blender_vrm.py` |
