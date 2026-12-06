# 13 Emotes and models

Emotes and character models are data: add motion to a manifest, or change a model with an
override file or Blender. Every step below is a command whose output is text or an image, so the
whole loop works without opening the game. Commands are shown as `grphx`; on Windows that is
`build/windows-debug/grphx.exe`, and any preset's binary works the same way.

Private motion, models and override images go in `assets/private/`, or are named `*.private.*`.
Both are git-ignored.

## 13.1 The loop

**An emote**

1. Get motion (13.3) and list it in `assets/motion/emotes.json`, or `emotes.private.json` for
   anything that must not be published (13.2). Don't write poses in C++: hand-written motion
   looks stiff.
2. Look at it:

   ```sh
   grphx --emote Wave --contact-sheet .cache/sheets/wave.png --display 2
   ```

   Saves one image, then quits. The top row shows eight moments from the front, the bottom row
   the same moments from the side. `--sheet-angle 180` turns the second row (degrees from the
   front towards the character's right), `--sheet-moments 12` adds moments, `--sheet-zoom 2`
   frames closer for hands or clothes, and `--sheet-elevation 60` looks down for floor poses.
   Only the ground and the character are drawn. Judge the motion from the PNG.
3. Check it: `grphx --check-emote Wave` (or `all`). No window; it prints problems and suggested
   contacts, and exits 0 when clean. 13.6 explains each finding.
4. Fix and repeat 2–3. Most fixes are manifest keys: `stance`, `start`, `span`, `rate`,
   `layers`, `mirror`.
5. Copy the check's `suggested contact` lines into the emote's `contacts` (13.5), then look
   again.
6. Check other builds: `grphx --check-model all` ends with a problems-per-character table. Look
   at the flagged characters with `--character <name> --emote <emote> --contact-sheet`.
7. Play it: hold B, aim at it and release. Run `grphx --validation --autopilot --frames 600`
   before finishing.

Emotes bake at startup, so a changed manifest or motion file takes effect on the next run with
no rebuild. A bad entry is skipped with a warning that names the key.

**A model**

1. Inspect it: `grphx --inspect-model Foo` prints the humanoid bones, every mesh with its
   materials and blend shapes, the textures, the spring chains (soft tissue, hair, garments) and
   the expressions, plus whether an override file exists. Use these names later.
2. Look at it:

   ```sh
   grphx --character Foo --model-sheet .cache/sheets/foo.png --display 2
   ```

   The top row shows it standing from the front, three-quarter, side and back; the bottom row
   shows the head. `--sheet-zoom 3` frames three times as close, around the hips, for clothes.
   `--character` takes the name the level menu shows, so a variant is `"Foo Red"`.
3. Change it: an override file next to the model (13.7) covers hiding, recolouring, textures,
   bone scales, spring tuning and variants without touching the file; Blender (13.8) edits the
   file itself.
4. Check it: `grphx --check-model Foo` (no window; checks the model and its variants, then
   plays every movement clip and emote, 13.9). `--check-model all` checks every character.
5. Look again, then play it: L opens the level menu.

The game reads models and override files at startup and when a character is selected.

## 13.2 The emote manifest

`assets/motion/emotes.json` lists the published emotes in wheel order.
`emotes.private.json` in the same folder has the same shape, is git-ignored, and adds to the
list. Unknown keys are errors, which catches typos.

```json
{
    "emotes": [
        {"name": "Talk", "file": "emotes.glb", "clip": "Idle_Talking_Loop", "stance": 0.4, "talks": true},
        {"name": "Moonwalk", "builtin": "Moonwalk", "glides": true},
        {"name": "Sit", "file": "emotes.glb", "clip": "Sitting_Enter", "loop": false, "then": "Sitting"},
        {"name": "Sitting", "file": "emotes.glb", "clip": "Sitting_Idle_Loop", "hidden": true}
    ]
}
```

| Key | Default | Meaning |
| --- | --- | --- |
| `name` | required | Shown in the wheel and used by `--emote`. Unique, and not a movement clip name. |
| `file`, `clip` | required | A motion file in `assets/motion/` and the clip in it. A missing clip lists the file's clips. |
| `builtin` | | A clip the game makes in code (`Moonwalk`, `Idle`, ...), in place of `file` and `clip` |
| `start`, `span` | 0, 1 | Trim to `start`..`start + span`, as fractions of the clip |
| `loop` | true | false: plays once, then fades back to standing |
| `hold` | false | A one-shot that keeps its last pose until the player moves |
| `then` | | Continue with this emote (enter, loop and exit sequences) |
| `hidden` | false | Not in the wheel; reached only through `then` |
| `reverse`, `mirror` | false | Play backwards; swap left and right |
| `rate` | 1 | Playback speed; 0.5 is half speed and twice as long |
| `stance` | 1 | Scales how far apart the feet stand. Library standing clips often look better at 0.4–0.6. |
| `talks` | false | Mouth moves as if speaking; the face relaxes |
| `glides` | false | The player moves backwards at the clip's speed (the moonwalk) |
| `layers` | | Clips blended over parts of the body (13.4) |
| `contacts` | | Where hands and feet touch the body, each other or the ground (13.5) |
| `comment` | | Free text, ignored |

Every clip of a `.private.` motion file that no entry uses also becomes an emote named after the
clip, which is handy for trying generated motion. Emotes play on the mannequin's 17 bones after
baking, then retarget onto the chosen character; fingers, toes and faces are not animated.

## 13.3 Motion sources

- **Libraries.** Universal Animation Library (CC0) is already in use. Unzip
  `UAL1_Standard_RM.glb` to `.cache/motion/`, list its clips, then extract the ones you want.
  Name every clip the output file should hold, not only the new one:

  ```sh
  python tools/extract_motion.py .cache/motion/UAL1_Standard_RM.glb --list
  python tools/extract_motion.py .cache/motion/UAL1_Standard_RM.glb assets/motion/emotes.glb \
      --leaves Head hand_l hand_r ball_l ball_r --clips Idle_Talking_Loop Dance_Loop ...
  ```

  Other libraries: CMU mocap is BVH; Mixamo is FBX (convert in Blender first). Mixamo and most
  commercial packs may not be redistributed, so keep their clips in `.private.` files. Bone
  names in the Mixamo, VRoid and Blender conventions are recognised; others can be renamed.

- **Generated.** When no library has the motion, `tools/generate_motion.py` runs MoMask locally
  on an NVIDIA GPU:

  ```sh
  python tools/generate_motion.py "a person waves with the right hand" --name Wave
  python tools/generate_motion.py "a person bows deeply, then stands up" --name Bow --seconds 4
  ```

  Output goes to `assets/motion/<name>_<n>.private.glb` and appears as emotes `Wave 1`,
  `Wave 2`, ...; keep the best and delete the rest. Prompts start "a person ...", with plain
  verbs and one action or a short sequence. Generation is random (`--seed` changes it). It cannot
  do fingers, faces, props or clips over 9.8 s, and its feet are IK-planted (`--no-foot-ik`
  keeps the raw output). MoMask is MIT-licensed but trained on HumanML3D (AMASS, research
  only), so keep generated motion private. Set it up once with `sh tools/setup_momask.sh`
  (about 5 GB); `--momask <folder>` or `GRPHX_MOMASK` points at another checkout.

- **Converted.** `tools/motion_to_glb.py` converts BVH (CMU, Rokoko, Cascadeur) and SMPL,
  SMPL-H or SMPL-X `.npz` (AMASS and motion-generation models; keeps 22 body joints):

  ```sh
  python tools/motion_to_glb.py capture.bvh assets/motion/capture.private.glb --name Cheer
  python tools/motion_to_glb.py clip.npz assets/motion/clip.private.glb --name Stretch --up z
  ```

  Options: `--up` (defaults to y for BVH, z for `.npz`), `--fps`, `--start`/`--end` in seconds,
  and `--rename FROM=TO` with regular expressions. The source may use any rest pose, size or
  facing; retargeting measures those. Video-to-motion tools also produce SMPL or BVH.

## 13.4 Combining clips

New emotes from existing clips, no new motion files. Layers bake in order over the main clip:

```json
{"name": "Chatty dance", "file": "emotes.glb", "clip": "Dance_Loop", "stance": 0.6,
 "layers": [{"file": "emotes.glb", "clip": "Idle_Talking_Loop", "part": "upperBody"}]}
```

| Layer key | Default | Meaning |
| --- | --- | --- |
| `file`, `clip` | required | The layer's motion |
| `part` | `upperBody` | `fullBody`, `upperBody`, `lowerBody`, `arms`, `leftArm`, `rightArm`, `head` |
| `additive` | false | Add the layer relative to its first frame instead of replacing the part |
| `weight` | 1 | 0 to 1 |
| `start`, `span` | 0, 1 | Trim the layer |

A looping layer repeats over the main clip; choose lengths that divide the main clip's, or the
check reports a pop. `mirror` and `rate` apply after the layers.

## 13.5 Contacts: one emote on every build

An emote is made on the mannequin. On a character with wider hips or longer arms, a hand meant
to rest on a thigh sinks in, floats, or misses. Contacts name what a hand or foot touches; on
each character the game finds the same place on that body and bends the limb there with two-bone
IK.

```json
{"name": "Sitting", "file": "emotes.glb", "clip": "Sitting_Idle_Loop",
 "contacts": [
     {"limb": "leftHand", "on": "leftUpperLeg"},
     {"limb": "rightHand", "on": "rightUpperLeg", "from": 0.2, "to": 0.9},
     {"limb": "leftFoot", "on": "ground"}
 ]}
```

| Key | Default | Meaning |
| --- | --- | --- |
| `limb` | required | `leftHand`, `rightHand`, `leftFoot`, `rightFoot`, `leftForearm`, `rightForearm` |
| `on` | required | `ground`; `otherHand` for hands; a body part: `hips`, `spine`, `head`, `leftUpperLeg`, `leftLowerLeg`, `leftUpperArm`, `leftLowerArm`, and the right equivalents |
| `from`, `to` | 0, 1 | When the touch holds, as fractions of the emote; it fades in and out |

- **The same place** is the same position along the part (from its joint to the next) and around
  it, in units of the part's thickness measured from the mesh. A hand on the mannequin's thigh
  lands on any character's thigh at the same height along it.
- **Don't guess.** `--check-emote` prints `suggested contact` lines for the touches it finds
  (hands on body parts, hands together, hands on the ground, feet planted while crouching or
  sitting). Copy them, then look at a different build.
- A forearm contact on the ground supports an elbow-and-wrist pose; use it in place of that
  arm's hand contact for the same interval.
- If contacts still fail on one character, its override can spread the arms or legs for that
  emote or turn the contacts off (13.7).

## 13.6 What the emote check reports

The check measures the clip baked onto the mannequin (1.8 m) for physical plausibility. Whether
it is the requested motion is the contact sheet's job.

| Finding | Usual cause | Fix |
| --- | --- | --- |
| foot slides while planted | a pivot or shuffle in the source, or `stance` | Lower or remove `stance`, or trim it out; a moonwalk slides on purpose |
| both feet slide together | the source has root motion, removed when baked | Pick an in-place clip, or trim to the still part |
| foot sinks into the ground | the source's floor is not at its feet, or a kneeling pose | Usually the source; try another clip |
| knee bends backwards / folds through itself | broken source or a bad conversion | Another clip; check `--up` and `--rename` |
| limb passes through the torso or another limb | the source body was thinner, or the motion crosses | `stance`, `mirror`, another clip; small overlaps may be fine |
| off balance unless it sits or leans | a clip made for a chair or wall, or a lunge | Another clip, unless it is meant to sit on air |
| pops where the loop restarts | a clip that is not a clean loop, or a layer length that does not divide | `loop: false`, another `span`, matching layer lengths |
| snaps by many degrees in one frame | a glitch in the source | Trim around it (`start`, `span`), or pick another clip |
| nothing touches the ground for N% | a jump or float | Use an in-place version; the game's physics makes the jump arc |
| head turns from the chest | an extreme look or a bad conversion | Usually the conversion's bone mapping |

The notes add hip height, ground contact time, worst balance and the fastest bone, then the
suggested contacts not yet in the manifest.

## 13.7 Model override files

An override is a JSON file next to the model, named `<model>.json` (`Foo.vrm` reads
`Foo.vrm.json`). It changes how the game shows the model; the file stays untouched.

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
| `hide` | Mesh nodes, meshes or materials whose triangles are left out |
| `materials` | Per material: `color` replaces the base colour, `tint` multiplies it, `texture` replaces the texture (a PNG, or `false` to drop it), `cutoff` sets the alpha-test threshold |
| `images` | Per image name or index: a PNG that replaces it everywhere |
| `bones` | Per humanoid bone or node: `scale`, a number or `[x, y, z]`, scales everything the bone carries |
| `springs` | Tunes chains whose joint name contains `match` (empty: all): `stiffness`, `drag`, `gravity` multiply the model's values |
| `emotes` | Per emote: `armSpread`/`legSpread` in degrees (below 0: together), or `"contacts": false` |
| `variants` | Named sets applied on top; each becomes another character. `hide` and `springs` add, the rest replace by name |
| `comment` | Free text, ignored |

- Names are what `--inspect-model` prints; colours are linear RGB(A) from 0 to 1.
- A tint cannot lighten a dark texture. Replace the texture, or drop it and set a `color`.
- PNG paths are relative to the override file. Mistakes are warnings naming the `.json` file.
- For explicit garment fitting, `"skinMaterial": "BodySkin"` selects one visible body primitive,
  and a material override such as `"materials": {"LeftSleeve": {"skinRegion": "leftUpperArm"}}`
  restricts its tissue-weight transfer, size morph and clearance samples to that humanoid
  region. `"skinRegion": "none"` keeps authored weights and skips fitting.
- `--show-bindings` on a model sheet colours skin and clothing by the body region they follow,
  darker where clothing is too far from the skin to follow it; grey marks vertices nothing
  binds. The log names each colour's region.

The override changes only how the game shows the model. To change the file itself, use Blender.

## 13.8 Editing in Blender

`tools/blender_vrm.py` runs Blender without a window with the VRM add-on, so a model can be
edited from the command line:

```sh
python tools/blender_vrm.py assets/private/Foo.vrm --list
python tools/blender_vrm.py assets/private/Foo.vrm assets/private/foo_short.private.vrm --ops edits.json
python tools/blender_vrm.py assets/private/Foo.vrm assets/private/foo_custom.private.vrm --script edit.py
```

`--list` prints the meshes, materials, textures and blend shapes as Blender names them. It never
overwrites the input. `edits.json` is a list of operations applied in order; names accept
wildcards such as `"Hair*"`:

| Operation | Keys | Does |
| --- | --- | --- |
| `delete` | `objects` | Removes whole meshes |
| `delete_material_faces` | `objects`, `materials` | Cuts away the faces using those materials |
| `join` | `objects` | Merges meshes into the first |
| `decimate` | `objects`, `ratio` | Reduces triangles; not on meshes with blend shapes |
| `delete_shape_keys` | `objects`, `keys` | Removes blend shapes |
| `replace_image` | `image`, `file` | Replaces a texture and packs it into the file |
| `set_material_color` | `materials`, `color` | Sets the base colour, including MToon |
| `script` | `file` | Runs a Blender Python script with `bpy` and `objects` defined |

File paths are relative to the edits file. For anything the operations do not cover (sculpting,
new geometry, UVs, rigging), write a script against the Blender API. Output to `.vrm` keeps the
humanoid bones, spring bones, expressions and licence; `.glb` drops the VRM data. Removing
clothes keeps the soft-tissue physics on the bones: check the printed chains, or
`--check-model`, for the upper and lower tissue joints, length and radius. Export can rename
meshes and materials slightly; inspect the result before writing overrides for it.

**Setup:** install Blender 4.2+ and the VRM add-on (MIT), then enable it:

```sh
blender -c extension install-file -r user_default --enable VRM_Addon_for_Blender-Extension-*.zip
```

The tool finds Blender through `BLENDER`, then `PATH`, then the usual install folders;
`--blender <exe>` overrides that.

## 13.9 What the model check reports

The check measures the model as the game shows it: fitted to 1.6 m, with overrides, posed by the
retarget, with the springs simulated. Whether it looks right is the model sheet's job.

| Finding | Usual cause | Fix |
| --- | --- | --- |
| vertices have no bone weights | a mesh not skinned to the armature | Skin it in Blender, or hide it |
| weights do not add up to 1 | hand-edited weights or a bad export | Normalise all weights in Blender |
| a humanoid bone is not below another, or left and right are swapped | a wrong VRM bone table | Fix the humanoid mapping in Blender |
| the game cannot animate it | required humanoid bones are missing | Map them in Blender |
| no blink, or the blink barely moves | missing or empty expressions | Add the `blink` and `aa` expressions |
| over the triangle or texture budget | a heavy model | Decimate (not on blend-shape meshes), smaller textures |
| skin between two bones stretches | vertices weighted to distant bones, or a seam tearing in that pose | Fix the weights around the named bones; an extreme one-off pose may be acceptable |
| the mesh goes into the ground | long hair, a cape or skirt at the floor, or feet below their bones | Shorten or stiffen the part (`springs`), or accept it for sitting and lying |
| hair or garment springs sink into a collider | a chain too soft, or colliders too small | More `stiffness` or `drag` in `springs` |
| a spring joint keeps moving while standing still | hair jitter | More `drag` for that chain |
| the spring simulation blows up | broken spring settings | Lower `stiffness` and `gravity`, or fix the chain in Blender |

Normal skin stretching at bending joints (armpits, hips, neck) is not reported. The notes give
the size, texture memory, hip and head height, and each tissue chain's joints, length and hit
radius.

## 13.10 Where it lives

| What | Where |
| --- | --- |
| Emote manifest (`Emote`, `EmoteLayer`, `EmoteContact`) | `src/anim/emote_manifest.*` |
| Contacts and per-character tweaks (`EmoteFit`, `BodyShape`) | `src/anim/emote_fit.*`, applied in `Player::animate` |
| Contact suggestions | `suggestContacts` in `src/anim/motion_check.cpp` |
| Baking (retarget, trim, stance, layers, mirror, rate) | `bakeEmotes` and `bakeEmote` in `src/anim/mannequin.cpp` |
| Playback (fade, one-shot, hold, then) | `Player::playEmote`, `Player::blendEmote` in `src/game/player.cpp` |
| Emote wheel | `src/game/emote_wheel.*` |
| Contact and model sheets | `src/dev/contact_sheet.*`, called from `src/app.cpp` |
| Motion check (`--check-emote`) | `src/anim/motion_check.*` |
| Model report (`--inspect-model`) | `src/anim/model_report.*` |
| Override files: reading and applying | `src/anim/model_overrides.*`, `loadRig` in `src/anim/animation.cpp` |
| Variants as characters | `findCharacters` in `src/app.cpp` |
| Model check (`--check-model`) | `src/anim/model_check.*` |
| Blender tool | `tools/blender_vrm.py` |
| Motion tools | `tools/extract_motion.py`, `tools/motion_to_glb.py`, `tools/generate_motion.py` |
