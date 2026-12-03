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

Shaders in `shaders/` hot-reload when you save them while the game is running.

Command line options: `--validation`, `--no-validation`, `--dev`, `--autopilot`, `--frames <n>`, `--capture <file.png>`;
anti-aliasing: `--no-taa`, `--taa-box`, `--render-scale <s>`, `--dlss <mode>`, `--dlss-preset <p>`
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

Walls can be run along and jumped off: jump at a wall while running fast along it to wall run,
jump again to kick off (back and forth between two walls as often as you like), and hold
towards a wall while falling to slide down it. `--start-at-parkour` starts at a course of walls
south-east of the tea hill.

A lake lies in the meadow north of the tea hill; `--start-at-lake` starts on its shore. Its
waves are simulated on the GPU every frame (an FFT of a wind-wave spectrum in three cascades,
plus ripples where the player wades), and it reflects the scene through a planar reflection,
refracts and absorbs what lies below, and foams on breaking crests and along the shore. Wind,
waves and the water's colour are in the dev mode's Water section.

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
