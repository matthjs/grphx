# grphx

Built with C++23, Vulkan 1.4 and Slang.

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

Command line options: `--validation`, `--no-validation`, `--dev`, `--autopilot`, `--frames <n>`, `--capture <file.png>`.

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

## License

[Mozilla Public License 2.0](LICENSE)
