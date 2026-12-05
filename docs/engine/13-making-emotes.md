# 13 Making emotes

How to add an emote: find or make the motion, list it, look at it, check it, fix it. Every step
is a command, and every result is an image or text, so you can do the whole loop without
watching the game. Read this before you touch emote motion. Most emotes need no C++ at all.

## 13.1 The loop

1. **Get motion.** Use the first of these that fits:
   - a clip from a motion library (13.3)
   - a combination of existing clips (13.5)
   - a generated clip (13.4)

   Don't write poses in C++: hand-written motion looks stiff.
2. **List it** in `assets/motion/emotes.json`, or in `emotes.private.json` for anything that must
   not be published (13.2).
3. **Look at it:**

   ```sh
   build/windows-debug/grphx.exe --emote Wave --contact-sheet .cache/sheets/wave.png --display 2
   ```

   This saves one image, then quits (about 5 s). The top row shows 8 evenly spaced moments from
   the front, and the bottom row the same moments from the side. Each tile is labelled with its
   time. Only the ground and the character are drawn, with no grass, water or props. Change the
   number of moments with `--sheet-moments 12`. `--sheet-angle 180` shows the second row from
   the back instead (any angle from the front, towards the character's right), and
   `--sheet-zoom 2` frames twice as close, for details such as hands or clothes; `--sheet-elevation 60`
   looks down from above, for floor poses. Open the PNG and judge the motion: is it what
   was asked for, does it read clearly, do the limbs stay out of the body?
4. **Check it:**

   ```sh
   build/windows-debug/grphx.exe --check-emote Wave    # or: --check-emote all
   ```

   This needs no window and prints a report:

   ```
   Emote "Sit" (1.30 s, plays once): 1 problem(s)
     problem: off balance by up to 31 cm (backwards) 0.58-1.30 s: it would fall over, ...
     note: the hips move between 58% and 97% of their standing height
   ```

   The exit code is 0 when nothing is found and 1 otherwise. 13.7 explains each finding and its
   usual fix.
5. **Fix it, then repeat 3 and 4.** Most fixes are manifest keys: `stance`, `start` and `span`,
   `rate`, `layers`, `mirror`.
6. **Add its contacts** (13.6): copy the check's `suggested contact` lines into the emote's
   `contacts`, so characters of other builds keep the touches.
7. **Check it on every character:** `grphx --check-model all` ends with a table of problems per
   character and clip. Look at the characters it flags with
   `--character <name> --emote <emote> --contact-sheet`.
8. **Play it** in the game: hold B, aim at it and release. The scroll wheel turns the wheel's
   pages. Also run `grphx --validation --autopilot --frames 600` before finishing, as
   `AGENTS.md` requires.

Emotes bake at startup, so a changed manifest or motion file takes effect at the next run, with
no rebuild. A bad manifest entry is skipped with a warning that names the key. Look for
`[warn] Emote` lines in the output.

## 13.2 The manifest

`assets/motion/emotes.json` lists the published emotes in wheel order. `emotes.private.json`
in the same folder has the same format, is git-ignored, and adds to the list. Unknown keys are
errors, which catches typos.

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
| `name` | required | Shown in the wheel and used by `--emote`. Must be unique and differ from the movement clips (Idle, Walking, ...). |
| `file` | required | A motion file in `assets/motion/` (`.glb`, `.gltf`, `.vrm`) |
| `clip` | required | The clip in that file. If it's missing, the warning lists the clips the file has. |
| `builtin` | | Use a clip the game makes in code (`Moonwalk`, or a movement clip such as `Idle`), in place of `file` and `clip` |
| `start`, `span` | 0, 1 | Trim the clip to the part from `start` to `start + span`, as fractions of its length |
| `loop` | true | false: plays once, then the emote ends and fades back to standing |
| `hold` | false | A one-shot that keeps its last pose until the player moves |
| `then` | | A one-shot that continues with this emote, for enter, loop and exit sequences |
| `hidden` | false | Not in the wheel; only reached through `then` |
| `reverse` | false | Plays the clip backwards |
| `mirror` | false | Swaps left and right |
| `rate` | 1 | Playback speed. 0.5 is half speed and twice as long. |
| `stance` | 1 | Scales how far apart the feet stand. Library standing clips look better narrower (0.4 to 0.6). |
| `talks` | false | The mouth moves as if speaking, and the face relaxes |
| `glides` | false | The player moves backwards at the clip's speed (the moonwalk) |
| `layers` | | Other clips blended over parts of the body (13.5) |
| `contacts` | | Where hands and feet touch the body, each other or the ground (13.6) |
| `comment` | | Free text, ignored |

Every clip of a `.private.` motion file that no manifest entry uses also becomes an emote,
named after the clip. That's handy for trying out generated motion before listing it.

Emotes play on the mannequin skeleton first. The game bakes them onto the mannequin's 17 bones
at startup, then retargets the result to the chosen character. Fingers, toes and face aren't
animated by emotes.

## 13.3 Motion from libraries

This is the first choice: real recorded motion, retargeted onto the character.

- **Universal Animation Library** (CC0, already used, `Universal Animation Library*.zip` in the
  repo root, git-ignored). Unzip `UAL1_Standard_RM.glb` to `.cache/motion/`, then list what it
  has, with each clip's length:

  ```sh
  python tools/extract_motion.py .cache/motion/UAL1_Standard_RM.glb --list
  ```

  Then extract the clips you want into a motion file. Extraction keeps only the bones down to the
  listed leaves and drops the mesh. Name every clip that file should hold, not only the new one:

  ```sh
  python tools/extract_motion.py .cache/motion/UAL1_Standard_RM.glb assets/motion/emotes.glb \
      --leaves Head hand_l hand_r ball_l ball_r --clips Idle_Talking_Loop Dance_Loop ...
  ```

  `emotes.glb` holds the published emote clips. The current list is in the manifest.
- **Other libraries** in glTF or BVH. If a library isn't glTF, convert it with
  `tools/motion_to_glb.py` (13.4).
  - CMU motion capture: BVH, free to use.
  - Mixamo: FBX, so convert it in Blender first. Its licence doesn't allow redistributing the
    files, so they can only go in `.private.` files.
  - Most commercial packs have the same restriction as Mixamo. Check before you commit.

  Bone names in the Mixamo, VRoid or Blender (rigify-style) conventions are recognised. Rename
  others with `motion_to_glb.py --rename`.

## 13.4 Generated and converted motion

**From text.** When no library has the motion, generate it with
`tools/generate_motion.py`. It runs MoMask, a text-to-motion model, locally on the GPU:

```sh
python tools/generate_motion.py "a person waves with the right hand" --name Wave --samples 3
python tools/generate_motion.py "a person bows deeply, then stands up" --name Bow --seconds 4
```

- Output goes to `assets/motion/<name>_<n>.private.glb`, which the game picks up as emotes
  `Wave 1`, `Wave 2` and so on. Look at each on a contact sheet, check it, and keep the best.
  Remove the rest.
- Generation is random: a different `--seed` gives a different result.
- Write prompts like its training data, starting "a person ...", with plain verbs and one action
  or a short sequence.
- It can't do: fingers, faces, props, exact timing to music, or very long clips (9.8 s at most).
- Its feet are planted by inverse kinematics; `--no-foot-ik` gives the raw output when that
  version looks worse.
- **Licence:** MoMask is MIT-licensed, but it was trained on HumanML3D, which comes from AMASS,
  whose licence is for research only. Keep generated motion in `.private.` files.

Set up MoMask once, outside the repo. It needs about 5 GB and an NVIDIA GPU, and takes a few
minutes:

```sh
sh tools/setup_momask.sh            # into C:/dev/momask, or give a folder
```

`--momask <folder>` or the `GRPHX_MOMASK` environment variable points the tool at another
checkout.

**From files.** `tools/motion_to_glb.py` converts two formats:
- BVH: CMU mocap, Rokoko, Cascadeur, MoMask and most motion tools.
- SMPL, SMPL-H or SMPL-X parameters (`.npz`): AMASS and most motion-generation models. It keeps
  the 22 body joints.

```sh
python tools/motion_to_glb.py capture.bvh assets/motion/capture.private.glb --name Cheer
python tools/motion_to_glb.py clip.npz assets/motion/clip.private.glb --name Stretch --up z
```

- `--up`: the source's up axis. It defaults to y for BVH and z for `.npz`, as AMASS stores it.
- `--fps`: the frame rate, when the file doesn't say.
- `--start` and `--end`: trim the clip, in seconds.
- `--rename FROM=TO`: rename bones, with regular expressions.

The rest pose may be a T-pose, any size, facing any way: the retarget measures proportions and
facing itself. Video-to-motion tools (GVHMR, WHAM, Rokoko Vision) produce SMPL or BVH, so their
output goes through the same converter.

## 13.5 Combining clips

New emotes from existing clips, with no new motion files. Layers bake in order over the main
clip:

```json
{"name": "Chatty dance", "file": "emotes.glb", "clip": "Dance_Loop", "stance": 0.6,
 "layers": [{"file": "emotes.glb", "clip": "Idle_Talking_Loop", "part": "upperBody"}]}
```

| Layer key | Default | Meaning |
| --- | --- | --- |
| `file`, `clip` | required | The layer's motion |
| `part` | `upperBody` | `fullBody`, `upperBody` (chest, head, arms), `lowerBody` (hips and legs), `arms`, `leftArm`, `rightArm`, `head` |
| `additive` | false | Adds the layer's motion relative to its first frame, instead of replacing the part's pose |
| `weight` | 1 | 0 to 1 |
| `start`, `span` | 0, 1 | Trim the layer's clip |

- A looping layer repeats over the main clip. Choose layers whose length divides the main
  clip's, or `--check-emote` reports a pop where the loop restarts.
- `mirror` and `rate` apply after the layers.

## 13.6 Contacts: one emote on every build

An emote is made on the mannequin. Played on a character with wider hips, longer arms or a
bigger head, a hand meant to rest on a thigh sinks into it or floats above it, and clapping hands
miss. Contacts fix this: they say what a hand or foot touches. On each character the game finds
the same place on that character's body and bends the arm or leg there (two-bone IK).

```json
{"name": "Sitting", "file": "emotes.glb", "clip": "Sitting_Idle_Loop",
 "contacts": [
     {"limb": "leftHand", "on": "leftUpperLeg"},
     {"limb": "rightHand", "on": "rightUpperLeg", "from": 0.2, "to": 0.9},
     {"limb": "leftFoot", "on": "ground"}
 ]}
```

| Contact key | Default | Meaning |
| --- | --- | --- |
| `limb` | required | `leftHand`, `rightHand`, `leftFoot`, `rightFoot`, `leftForearm`, `rightForearm` |
| `on` | required | `ground`; `otherHand` for hands; or a body part: `hips`, `spine` (the torso), `head`, `leftUpperLeg` (the thigh), `leftLowerLeg` (the shin), `leftUpperArm`, `leftLowerArm`, and the same on the right |
| `from`, `to` | 0, 1 | When the touch holds, as fractions of the emote. It fades in and out at the ends. |

- **"The same place"** means the same position along the part (from its joint to the next one)
  and around it, in units of the part's thickness. Each body's thickness is measured from its
  mesh. So a hand resting on the mannequin's thigh rests on any character's thigh, at the same
  height along it.
- **Don't guess the contacts.** `--check-emote` prints `suggested contact` lines for the
  touches it finds in the motion. It detects hands on body parts, hands together, hands on the
  ground, and feet planted while crouching or sitting. Copy them, then look at the result on a
  character of a different build.
- Use a forearm contact with `"on": "ground"` when the elbow and wrist both support the pose.
  Use it in place of that arm's hand contact for the same interval.
- **Per-character tweaks:** when contacts aren't enough for one character, its override file can
  turn its arms or legs further apart for one emote, or turn the contacts off (chapter 14.2).
- The model check plays emotes with their contacts and tweaks, as the game does.

## 13.7 What the check reports, and fixes

The check measures the clip baked onto the mannequin, in metres at the game's height of 1.8 m.
It judges physical plausibility. Whether the motion is what was asked for is the contact sheet's
job.

| Finding | Usual cause | Fix |
| --- | --- | --- |
| foot slides while planted | a pivot or shuffle in the source, or `stance` pulling the feet | Lower or remove `stance`, or trim it out. A moonwalk slides on purpose. |
| both feet slide together | the source moves the whole body (root motion), and baking keeps it in place | Pick an in-place clip, or trim to the part that stays in place |
| foot sinks / ... goes into the ground | the source's floor isn't at its feet, or a kneeling pose | Usually the source. Try another clip. |
| knee bends backwards / folds through itself | broken source data or a bad conversion | Another clip, or check `--up` and `--rename` |
| arm passes through the torso / legs or forearms pass through each other | the source body was thinner, or the motion crosses | `stance`, a different clip, `mirror`; small overlaps may be fine |
| off balance ... unless it sits or leans on something | a clip made for a chair or wall, or a lunge | Pick another clip, unless the emote is meant to sit on air |
| pops where the loop restarts | the clip isn't a clean loop, or a layer's length doesn't divide the main clip's | `loop: false`, a different `span`, matching layer lengths |
| ... snaps ... degrees in one frame | a glitch in the source | Trim around it (`start`, `span`) or pick another clip |
| nothing touches the ground for N% | a jump or float | For a jump, the game's physics makes the arc. Use an in-place version. |
| head turns ... from the chest | an extreme look or a bad conversion | Usually the conversion's bone mapping |

The notes give context: how far the hips drop (sitting, crouching), how much of the time a foot
is down, the worst balance, and the fastest bone. Then come the suggested contacts not yet in the
manifest (13.6).

## 13.8 Where it lives

| What | Where |
| --- | --- |
| Manifest parsing (`Emote`, `EmoteLayer`, `EmoteContact`, `BodyPart`) | `src/anim/emote_manifest.*` |
| Contacts and tweaks on each character (`EmoteFit`, `BodyShape`) | `src/anim/emote_fit.*`, applied in `Player::animate` |
| Contact suggestions | `suggestContacts` in `src/anim/motion_check.cpp` |
| Baking: retarget, trim, stance, layers, mirror, rate | `bakeEmotes` and `bakeEmote` in `src/anim/mannequin.cpp` |
| Playback: blend in and out, one-shot, hold, then | `Player::playEmote`, `Player::blendEmote` in `src/game/player.cpp` |
| Wheel with pages | `src/game/emote_wheel.*` |
| Contact sheet | `src/dev/contact_sheet.*`, used from `src/app.cpp` |
| Motion check | `src/anim/motion_check.*` (`--check-emote`, run from `src/main.cpp`) |
| Tools | `tools/extract_motion.py`, `tools/motion_to_glb.py`, `tools/generate_motion.py` |
