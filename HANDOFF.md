# Handoff: pose fitting, garment binding and pose checks

State on branch `dev`. Read this before continuing the work that was in progress when this
session ended.

## What this work is

Making a private floor-pose emote (hands and knees, chest low) look right on characters of
different builds, and making clothing follow deep poses: the legs, arms, hands and fitted clothing
rest on the floor or body instead of floating, sinking or being pierced. The private assets used
to test it live outside the repository.

## Implemented

### Shared posing: `src/anim/character_pose.{hpp,cpp}`

`poseCharacter(mannequin, model, retarget, fit, source, play, gazeYaw, outfitClearance)` is the
one path the game (`Player::animate`) and the checks (`model_check`, `pose_check`) use, so the
checks see exactly what the game shows. The emote fit is optional (`nullptr` for the mannequin).
Outfit clearance is applied **before** the emote contacts so a hand placed on the floor is not
pushed away afterwards.

### EmoteFit ownership: `src/app.cpp`, `src/game/player.*`

`EmoteFit` is built while the character loads, **before** the CPU mesh is freed (the crash that
ended the previous session). `CharacterOption::fit` / `pendingFit` hold it; `Player` keeps an
`EmoteFit const *` and `setAppearance(model, retarget, fit)` takes it.

### Contact IK: `src/anim/limb_ik.{hpp,cpp}`

- `limbChain`, `reachLimb`, `turnNode`, `arc` are shared by `EmoteFit` contacts and the ledge
  reach in `Player::reachForLedge`.
- `LimbSurface` stores every relevant surface point with its real skinning influences (four
  bones), so fingers and toes turn with their own bones instead of riding rigidly on the hand or
  foot. Points are reduced to support points spread over directions (`keepExtremes`) so the
  lowest point is always present; a stride-based reduction had dropped it.
- `restOnGround` raises the *actual lowest point* rather than the joint past it, samples past
  the joint ends (`kBeyond`, for kneecaps and calf bulges), rests the whole lower segment, and
  uses 6 passes.
- New `leftShin`/`rightShin` ground contacts; `kneel` lowers (or raises) the hips by the knees'
  gap and bends the spine so the shoulders stay put.

### Garment binding: `src/anim/garment_layers.cpp`, `src/anim/skin_surface.cpp`

- **Skin detection** now picks the primitive reaching the most humanoid regions first, then the
  one carrying the most soft-tissue chains and closest to the tissue bones. The old order picked
  tight garments as "the body" when their tissue coverage was higher than the body's.
- **Tight clothing** (within 3 cm of the skin, not moved by garment spring bones) takes the
  skin's weights whole from the nearest skin triangle; loose garments keep their own bones and
  only share the tissue bones. This is standard weight transfer and fixes fitted garments
  sinking into the body during deep bends.

### Pose check: `src/anim/pose_check.{hpp,cpp}`, `src/main.cpp`

`grphx --check-pose "<emote>" --character <model> [--pose-time <s>] [--pose-save <file>]
[--pose-compare <file>]` poses a character without opening the game and prints measurements:
limb heights, angles and spacing; skin below the ground and inside other limbs; clothing
penetration, distance from the body and spread on the ground; problems and "looks fine".

The clothing measurements now:
- ignore the body's own head, ears and eyes (they overlap the torso at the neck by design),
- ignore hair that is spring-driven,
- count only penetration that the **pose** causes, relative to the rest pose, so clothing modelled
  partly inside the body is not blamed on animation.

`--show-bindings` (documented in `docs/engine/14-editing-models.md`) colours garment vertices by
the body region they bind to.

## Verified

- Debug and Release build with no warnings; `tools\tidy.bat` reports nothing; `tools\format.bat`
  has run.
- `grphx --validation --autopilot --frames 600 --display 2`: **0 validation errors**.
- The floor pose on the base test character (outer outfit hidden): knees, shins, feet, toes, forearms and hands all rest
  0.0–0.4 cm above the floor; skin below ground 0.0 cm; clothing penetration 0.
  (Before this work: knees floated 2–3 cm, hands sank up to 4 cm.)
- On a clothed test character: boots and forearms rest; the remaining problems are the coat and
  dress (63 cm of cloth spread on the ground, 100 vertices through the body by 5.7 cm).
- On a fitted-garment test model: the garment follows the body; 26 vertices at the hip crease
  are newly inside it by up to 1.7 cm.
- All models still report one flag: `head in the leftUpperArm by 4.0 cm` in the floor pose (the
  upper arms crowd the head; see below).

## Still to do, in priority order

1. **Low-resolution cloth simulation for loose skirts and coats**, with thigh and ground
   collision, driving the detailed garment. This is what fixes the 63 cm splay and the coat
   passing through the body in the floor pose. Suggested shape:
   - a coarse proxy grid pinned at the waist/shoulders, simulated with position-based dynamics
     (or Verlet) at a fixed small step;
   - garment vertices bound by barycentric coordinates to proxy triangles, so visual edits do not
     invalidate the simulation;
   - collisions against the body (capsules from `LimbSurface`/`BodyShape`, or the skin surface)
     and the ground;
   - a load-time binding pass plus a diagnostic in `--check-pose` for proxy/render mismatch.
2. **Pose-driven corrective shapes** for deep hip and knee bends, on the body and fitted clothing.
   They would address the 26 vertices at the hip crease, coat and dress creases at the hip, and
   the `head in leftUpperArm` crowd if implemented as a collision correction.
3. **Finish the head/arm case**: the upper arms crowd the head in the floor pose on every build.
   Options: an `emotes` override `armSpread` for this pose, collision-aware upper-arm placement
   after the contacts, or a corrective. Check the source mannequin first to see whether it is
   authored in.
4. **Contact polish**: one hand rests 2.4 cm above the floor while the other rests at 0.3 cm
   (likely asymmetric weights on the hand); the body's upper legs are flagged 3.0–3.1 cm inside
   the spine when clothed, which may be the waist crease rather than a defect.
5. Re-run `grphx --check-model all` after any change; it plays every clip and emote on every
   model and is the broad regression net.

## Notes and gotchas

- The mannequin path must keep working with a null fit.
- `EmoteFit` caches `BodyShape` and `LimbSurface`, both measured at load; do not build it after
  the CPU mesh is released.
- Keep outfit clearance before the emote contacts in `poseCharacter`.
- `SkinSurface` skin selection is region-first now; soft-tissue weight alone mispicks fitted
  garments.
- The clothing check compares against the rest pose; a garment modelled inside the body will not
  be reported, which is intentional.
- Private models and overrides stay outside the repository (`assets/private/` is git-ignored);
  do not commit them or their details.
- Key commands:
  - Build: `cmd /c build\bind-build.private.bat`
  - Check a pose: `build\windows-release\grphx.exe --check-pose "<emote>" --character <model>`
  - Contact sheet: `build\windows-release\grphx.exe --character <model> --emote "<emote>"
    --contact-sheet build\pose.png --display 2`
  - Validation: `build\windows-debug\grphx.exe --validation --autopilot --frames 600 --display 2`
