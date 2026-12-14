cmake_minimum_required(VERSION 3.28)

project(grphx LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
# This build uses headers throughout. Avoid Ninja's module dependency pass for these targets.
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)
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

# Debug builds keep most of the game unoptimised for debugging, but the per-frame character
# simulation (skinning, spring bones, cloth) runs thousands of small vector operations a frame and
# is tens of times slower unoptimised: Fern's cloth alone took 40 ms a step. Build that part, and
# the texture compression, optimised in every configuration. The debug flags move from the
# directory defaults onto the game target, so no source file gets conflicting optimisation
# options. (Dependencies were configured above and keep their own flags.)
if(MSVC)
    foreach(flag /RTC1 /Od /Ob0)
        string(REPLACE "${flag}" "" CMAKE_CXX_FLAGS_DEBUG "${CMAKE_CXX_FLAGS_DEBUG}")
        string(REPLACE "${flag}" "" CMAKE_C_FLAGS_DEBUG "${CMAKE_C_FLAGS_DEBUG}")
    endforeach()
    set(GRPHX_DEBUG_OPTIONS /Od /Ob0 /RTC1)
    set(GRPHX_FAST_OPTIONS /O2)
else()
    set(GRPHX_DEBUG_OPTIONS -O0)
    set(GRPHX_FAST_OPTIONS -O2)
endif()

# Settings shared by the game and its simulation library.
function(grphx_configure target)
    target_include_directories(${target} PRIVATE src)
    target_compile_definitions(${target} PRIVATE
        GLM_FORCE_DEPTH_ZERO_TO_ONE
        GLM_ENABLE_EXPERIMENTAL
        $<$<PLATFORM_ID:Darwin>:VK_USE_PLATFORM_METAL_EXT> # Metal object export (gfx/metal_fx)
        $<$<PLATFORM_ID:Windows>:NOMINMAX WIN32_LEAN_AND_MEAN>
    )
    if(MSVC)
        target_compile_options(${target} PRIVATE
            /W4 /WX /permissive- /utf-8 /Zc:__cplusplus /external:W0)
    else()
        # Vulkan structs are routinely initialised with only some designated fields.
        target_compile_options(${target} PRIVATE
            -Wall -Wextra -Wpedantic -Werror -Wno-missing-field-initializers)
    endif()
endfunction()

# The BC7 encoder compresses whole textures while a character loads: optimised as well.
add_library(bc7enc STATIC ${bc7enc_SOURCE_DIR}/bc7enc.cpp)
target_include_directories(bc7enc SYSTEM PUBLIC ${bc7enc_SOURCE_DIR})
target_compile_options(bc7enc PRIVATE
    $<$<CONFIG:Debug>:${GRPHX_FAST_OPTIONS}> $<IF:$<CXX_COMPILER_ID:MSVC>,/W0,-w>)

add_library(grphx_simulation OBJECT
    src/anim/animation.cpp
    src/anim/limb_ik.cpp
    src/anim/emote_fit.cpp
    src/anim/body_colliders.cpp
    src/anim/soft_tissue_shape.cpp
    src/anim/garment_layers.cpp
    src/anim/secondary_animation.cpp
    src/anim/skin_surface.cpp
    src/anim/spring_bones.cpp
    src/anim/glb.cpp
    src/anim/vrm.cpp
    src/core/cache.cpp
    src/core/hash.cpp
    src/gfx/texture_compression.cpp
    src/gfx/vertex_packing.cpp
)
grphx_configure(grphx_simulation)
# Keep hot matrix operations inline when the executable also has unoptimised GLM instantiations.
target_compile_definitions(grphx_simulation PRIVATE $<$<CONFIG:Debug>:GLM_FORCE_INLINE>)
target_compile_options(grphx_simulation PRIVATE $<$<CONFIG:Debug>:${GRPHX_FAST_OPTIONS}>)
target_link_libraries(grphx_simulation PUBLIC glm::glm fastgltf::fastgltf stb bc7enc meshoptimizer)
if(TARGET fastgltf::simdjson)
    target_link_libraries(grphx_simulation PRIVATE fastgltf::simdjson)
else()
    target_link_libraries(grphx_simulation PRIVATE simdjson::simdjson)
endif()

# The simulation's objects come first: where it and the unoptimised game code both use a template
# (glm, the standard library), the linker keeps the first copy it meets, the optimised one.
add_executable(grphx
    $<TARGET_OBJECTS:grphx_simulation>
    src/main.cpp
    src/app/command_line.cpp
    src/app/app.cpp
    src/app/session.cpp
    src/core/game_loop.cpp
    src/core/paths.cpp
    src/gfx/context.cpp
    src/gfx/swapchain.cpp
    src/gfx/bindless.cpp
    src/gfx/shader_compiler.cpp
    src/gfx/pipeline_cache.cpp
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
    src/dev/contact_sheet.cpp
    src/dev/dev_ui.cpp
    src/dev/hardware_monitor.cpp
    src/physics/physics.cpp
    src/anim/character_pose.cpp
    src/anim/emote_manifest.cpp
    src/anim/inertializer.cpp
    src/anim/pose_check.cpp
    src/anim/mannequin.cpp
    src/anim/model_check.cpp
    src/anim/model_overrides.cpp
    src/anim/model_report.cpp
    src/anim/motion_check.cpp
    src/anim/motion_matching.cpp
    src/anim/retarget.cpp
    src/level/asset_library.cpp
    src/level/builtin_props.cpp
    src/level/json_reader.cpp
    src/level/json_writer.cpp
    src/level/level_io.cpp
    src/level/level_runtime.cpp
    src/world/mesh_builder.cpp
    src/world/perlin_noise.cpp
    src/world/static_model.cpp
    src/world/terrain.cpp
    src/world/world.cpp
    src/game/emote_wheel.cpp
    src/game/level_menu.cpp
    src/game/player.cpp
    src/game/player_camera.cpp
)

grphx_configure(grphx)
target_compile_options(grphx PRIVATE $<$<CONFIG:Debug>:${GRPHX_DEBUG_OPTIONS}>)

target_link_libraries(grphx PRIVATE
    grphx_simulation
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

# Use the same JSON parser as fastgltf for extensions it does not interpret.
if(TARGET fastgltf::simdjson)
    target_link_libraries(grphx PRIVATE fastgltf::simdjson)
else()
    target_link_libraries(grphx PRIVATE simdjson::simdjson)
endif()

if(GRPHX_PORTABLE)
    target_compile_definitions(grphx PRIVATE GRPHX_PORTABLE) # see src/core/paths.cpp
else()
    # Shaders are loaded from the source tree so they can be hot-reloaded while the game runs.
    target_compile_definitions(grphx PRIVATE
        GRPHX_SHADER_DIR="${CMAKE_CURRENT_SOURCE_DIR}/shaders"
        GRPHX_ASSET_DIR="${CMAKE_CURRENT_SOURCE_DIR}/assets")
endif()

slang_copy_runtime(grphx)
if(TARGET dlss_sdk)
    dlss_add_to(grphx)
endif()

# MetalFX (src/gfx/metal_fx.*) needs Objective-C++ and Apple's frameworks; elsewhere it is a
# stub that reports it as unavailable.
if(APPLE)
    target_sources(grphx PRIVATE src/gfx/metal_fx.mm)
    target_link_libraries(grphx PRIVATE
        "-framework Metal"
        "-framework MetalFX"
        "-framework Foundation"
        "-framework IOKit"
        "-framework CoreFoundation")
else()
    target_sources(grphx PRIVATE src/gfx/metal_fx_stub.cpp)
endif()
include(Package)
