# grphx

A fast, flowing third-person movement game across a dreamlike grassy meadow, and a playground for modern real-time graphics.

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
In VS Code, the CMake Tools extension picks up the presets automatically.

## Running

```sh
build/windows-debug/grphx.exe
```

| Key | Action |
|---|---|
| WASD | Move (relative to the camera) |
| Shift | Sprint |
| Space | Jump |
| Mouse | Look around |
| V | Toggle first person |
| R | Respawn (also resets crates and balls) |
| F1 / Esc | Toggle dev mode (frees the mouse; hold right mouse to look) |
| Tab | Free fly camera (WASD + Q/E, Shift = faster) |
| F12 | Screenshot (saved to `screenshots/`) |

Shaders in `shaders/` hot-reload when you save them while the game is running.

Command line options: `--validation`, `--no-validation`, `--dev`, `--autopilot`, `--frames <n>`, `--capture <file.png>`.

## License

[Mozilla Public License 2.0](LICENSE)
