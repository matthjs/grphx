cmake_minimum_required(VERSION 3.28)

project(grphx LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")

# The *-package presets turn these around to build a release someone can download and run.
option(GRPHX_PORTABLE "Find shaders and assets next to the executable (release packages)" OFF)
option(GRPHX_PROFILER "Build in the Tracy profiler client (listens for the Tracy app)" ON)

find_package(Vulkan 1.4 REQUIRED)
include(Slang)
include(Dependencies)
include(Dlss)
include(Format)

add_executable(grphx
    src/main.cpp
    src/app.cpp
    src/core/paths.cpp
    src/gfx/context.cpp
    src/gfx/swapchain.cpp
    src/gfx/bindless.cpp
    src/gfx/shader_compiler.cpp
    src/gfx/pipelines.cpp
    src/gfx/renderer.cpp
    src/gfx/render_graph.cpp
    src/gfx/transient_memory.cpp
    src/gfx/cloud_noise.cpp
    src/gfx/wave_simulation.cpp
    src/gfx/dlss.cpp
    src/gfx/vma_impl.cpp
    src/gfx/stb_impl.cpp
    src/scene/camera.cpp
    src/dev/dev_ui.cpp
    src/dev/hardware_monitor.cpp
    src/physics/physics.cpp
    src/anim/animation.cpp
    src/anim/mannequin.cpp
    src/anim/retarget.cpp
    src/world/mesh_builder.cpp
    src/world/perlin_noise.cpp
    src/world/terrain.cpp
    src/world/world.cpp
    src/game/player.cpp
    src/game/player_camera.cpp
)

target_include_directories(grphx PRIVATE src)

target_link_libraries(grphx PRIVATE
    imgui
    Vulkan::Vulkan
    Slang::Slang
    SDL3::SDL3-static
    glm::glm
    GPUOpen::VulkanMemoryAllocator
    vk-bootstrap::vk-bootstrap
    stb
    Tracy::TracyClient
    Jolt
    fastgltf::fastgltf
)

if(WIN32)
    target_link_libraries(grphx PRIVATE ole32 oleaut32 wbemuuid)
endif()

if(GRPHX_PORTABLE)
    target_compile_definitions(grphx PRIVATE GRPHX_PORTABLE) # see src/core/paths.cpp
else()
    # Shaders are loaded from the source tree so they can be hot-reloaded while the game runs.
    target_compile_definitions(grphx PRIVATE
        GRPHX_SHADER_DIR="${CMAKE_CURRENT_SOURCE_DIR}/shaders"
        GRPHX_ASSET_DIR="${CMAKE_CURRENT_SOURCE_DIR}/assets")
endif()

target_compile_definitions(grphx PRIVATE
    GLM_FORCE_DEPTH_ZERO_TO_ONE
    GLM_ENABLE_EXPERIMENTAL
    $<$<PLATFORM_ID:Windows>:NOMINMAX WIN32_LEAN_AND_MEAN>
)

if(MSVC)
    target_compile_options(grphx PRIVATE /W4 /WX /permissive- /utf-8 /Zc:__cplusplus /external:W0)
else()
    # Vulkan structs are routinely initialised with only some designated fields.
    target_compile_options(grphx PRIVATE -Wall -Wextra -Wpedantic -Werror -Wno-missing-field-initializers)
endif()

slang_copy_runtime(grphx)
if(TARGET dlss_sdk)
    dlss_add_to(grphx)
endif()
include(Package)
