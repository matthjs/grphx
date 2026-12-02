grphx
=====

Fast third-person movement across a dreamlike meadow, and a playground for real-time graphics.
Source code, issues and newer versions: https://github.com/matthjs/grphx

Running
-------
You need a GPU and driver with Vulkan 1.4 (any recent NVIDIA, AMD or Intel driver on Windows
and Linux; any Apple Silicon Mac).

Windows  Run grphx.exe. Windows SmartScreen may warn about an unknown publisher: choose
         "More info", then "Run anyway".

macOS    Move grphx.app to Applications and open it. It isn't signed by an Apple developer
         account, so macOS will refuse to open it the first time. Run this once in Terminal:
             xattr -dr com.apple.quarantine /Applications/grphx.app
         Apple Silicon Macs only.

Linux    Run ./grphx. Needs a 2024-or-newer distribution (glibc 2.39, e.g. Ubuntu 24.04 or
         Fedora 40) and the Vulkan loader (libvulkan1 / vulkan-loader), which desktop
         distributions install with the GPU driver.

Controls
--------
WASD move, mouse look, wheel zoom, Space jump (again in the air: double jump), Shift sprint,
Ctrl or C slide, V first person, R respawn, Tab free camera, F5 ball gun (hold the left mouse
button), F3 cycle shading styles (including a 90s "Retro" look), F1 or Esc developer mode with
every rendering setting, F2 FPS, F11 fullscreen, F12 screenshot.

Licenses
--------
grphx is licensed under the Mozilla Public License 2.0. It includes third-party software; see
the licenses folder (on macOS: grphx.app/Contents/Resources/licenses).
