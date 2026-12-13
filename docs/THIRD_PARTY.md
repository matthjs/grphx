# Third-party software in grphx packages

grphx itself is licensed under the Mozilla Public License 2.0 (`grphx-LICENSE.txt`). Its source
code is available at https://github.com/matthjs/grphx.

## Built into the executable

The full license of each is in this folder as `<name>-LICENSE.txt`.

| Library | License |
|---|---|
| SDL3 | zlib |
| GLM | MIT (or the Happy Bunny License) |
| Vulkan Memory Allocator | MIT |
| vk-bootstrap | MIT |
| Dear ImGui | MIT |
| stb | MIT (or public domain) |
| Jolt Physics | MIT |
| fastgltf | MIT |
| meshoptimizer | MIT |
| bc7enc (BC7 texture encoder) | MIT (or public domain) |
| simdjson and simdutf (used by fastgltf) | Apache-2.0 (or MIT) |
| Tracy (profiler client, compiled out of packages) | BSD-3-Clause |

## From the Vulkan SDK

Shipped as separate libraries next to the executable. These are under the Apache License 2.0,
whose text is in `Apache-2.0.txt`.

| Component | Files | License | Source |
|---|---|---|---|
| Slang shader compiler | `slang*` libraries | Apache-2.0 with LLVM exception | https://github.com/shader-slang/slang |
| Vulkan loader (macOS only) | `libvulkan` | Apache-2.0 | https://github.com/KhronosGroup/Vulkan-Loader |
| MoltenVK (macOS only) | `libMoltenVK` | Apache-2.0 | https://github.com/KhronosGroup/MoltenVK |

The Vulkan SDK lists every component and its license at https://vulkan.lunarg.com.

## Shared character animation

Both packs are released under CC0 1.0 Universal; `tools/extract_motion.py` shows how each file
is made.

- `assets/motion/locomotion.glb` (idle, walk, jog, sprint, jump, landing) comes from Quaternius'
  *Universal Animation Library*, the free Standard version with root motion
  (`UAL1_Standard_RM.glb`). `assets/motion/emotes.glb` (talking) comes from the same file.
  [Original assets and license](https://quaternius.itch.io/universal-animation-library)
- `assets/motion/strafe.glb` (running sideways) comes from Kay Lousberg's *KayKit Adventurers*,
  the pack's `Knight.glb`.
  [Original assets and license](https://github.com/KayKit-Game-Assets/KayKit-Character-Pack-Adventures-1.0)

## NVIDIA DLSS (Windows package only)

`nvngx_dlss.dll` is NVIDIA's DLSS library (DLSS SDK 310.9.16, https://github.com/NVIDIA/DLSS),
shipped next to the executable and built against NVIDIA's NGX SDK. It is proprietary software of
NVIDIA Corporation, not covered by grphx's license: it is distributed under the NVIDIA RTX SDKs
license, whose text is in `NVIDIA-DLSS-LICENSE.txt`. grphx is not sponsored or endorsed by NVIDIA.
