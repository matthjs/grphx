# grphx

Built with C++23, Vulkan 1.4 and Slang.

## Download

Ready-to-run builds for Windows, macOS (Apple Silicon) and Linux are on the
[Releases](https://github.com/matthjs/grphx/releases) page; each comes with a `README.txt` on how
to start it. You need a GPU driver with Vulkan 1.4.

## Building

Requirements:
- **Windows:** Visual Studio 2026 Build Tools ("Desktop development with C++"), Vulkan SDK 1.4+
- **macOS:** Xcode command line tools, CMake, Ninja, Vulkan SDK 1.4+ (MoltenVK)
- **Linux:** a C++23 compiler, CMake, Ninja, Vulkan SDK 1.4+

All other libraries are downloaded automatically during the first configure.

```sh
cmake --preset windows-debug        # or macos-debug / linux-debug
cmake --build --preset windows-debug
```

On Windows you can also run `tools\build.bat`, which sets up the MSVC environment for you.

**NVIDIA DLSS (optional, Windows and Linux):** configure with `-DGRPHX_DLSS=ON` to download
NVIDIA's DLSS SDK (the files needed, about 65 MB, into the build folder) and build DLSS in. The
SDK is under NVIDIA's own license (the RTX SDK license, in the SDK's `LICENSE.txt`), which you
accept by downloading or using it; without the option nothing of NVIDIA's is downloaded. The
`windows-package` preset turns it on, so release downloads include DLSS. DLSS then appears as an
anti-aliasing method in dev mode, on NVIDIA RTX GPUs. On Windows, the game starts in DLSS Quality when supported and uses TAA otherwise.

**MetalFX (macOS):** Apple's temporal and spatial scalers run through Metal objects exported from
MoltenVK (`VK_EXT_metal_objects`); nothing extra to install, and the `MTLFX*` frameworks come with
macOS. On Apple GPUs the game starts in MetalFX temporal (Quality: rendering at 0.67 of the
window's size) instead of TAA. Choose it in dev mode (Anti-aliasing) or with
`--metalfx temporal|spatial|dlaa|quality|balanced|performance`.

On macOS: `brew install cmake ninja llvm` (LLVM provides clang-format and clang-tidy), install
the LunarG Vulkan SDK and source its `setup-env.sh` in your shell profile so `VULKAN_SDK` is set.
Format with `tools/format.sh` and lint with `tools/tidy.sh`.
In VS Code, the CMake Tools extension picks up the presets automatically and copies the active
preset's `compile_commands.json` to `build/` for clangd. clangd must be on the `PATH` (on Windows,
let the LLVM installer add it; on macOS, link Homebrew's `clangd` into a directory on the `PATH`).

## Running

```sh
build/windows-debug/grphx.exe
```

Use `--level cloudbreak` to climb from the lake through the clouds. Add `--checkpoint 4` to
start at the foot of the cloud tower, `--checkpoint 5` for the bridge above the clouds, or
`--checkpoint 6` for the neon summit. The other levels are `meadow` (default) and `parkour`.

Shaders in `shaders/` hot-reload when you save them while the game is running.

Command line options: `--validation`, `--no-validation`, `--dev`, `--autopilot`, `--frames <n>`, `--capture <file.png>`;
anti-aliasing: `--no-taa`, `--taa-box`, `--render-scale <s>`, `--dlss <mode>`, `--dlss-preset <p>`,
`--metalfx <mode>`
(`grphx --help` lists them all).

Custom characters load in the background; the current character stays visible until the model is
ready.

A full-length mirror stands beside the tea table. It reflects the active character, including
in first person. Start in front of it with `--start-at-mirror`; use `--camera-distance 0` for
first person and `--camera-yaw 145` for an angled third-person view. For example:

```sh
build/windows-release/grphx.exe --validation --start-at-mirror --camera-distance 0
```

The reflection includes characters, objects, terrain and atmospheric sky. Grass blades and
volumetric clouds are currently omitted from the reflection pass.

## Releasing

Every push to `main` (merging `dev` into it) runs `.github/workflows/release.yml`: it builds the
downloadable packages on all three platforms and publishes them as a new GitHub release,
`v0.1.<run number>`. Change `VERSION` in the workflow for a bigger version step.

Running the Release workflow by hand from the Actions tab builds the packages without publishing
anything; download them from the run to try them first. To build one locally:

```sh
cmake --preset windows-package     # or macos-package / linux-package
cmake --build --preset windows-package
cmake --install build/windows-package --prefix package/grphx --component grphx
```

Package builds (`GRPHX_PORTABLE`) find their shaders next to the executable instead of in the
source tree, and leave out the Tracy profiler. What goes into each package is in
`cmake/Package.cmake`.

## License

[Mozilla Public License 2.0](LICENSE)
