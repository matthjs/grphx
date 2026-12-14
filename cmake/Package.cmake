# Install rules for a package someone can download and run without building anything
# (cmake --install, used by .github/workflows/release.yml). Only for GRPHX_PORTABLE builds: the
# game finds its shaders next to the executable (src/core/paths.cpp).
#
#   Windows: grphx.exe, the Slang DLLs and the MSVC runtime, shaders/. Vulkan comes with the
#            GPU driver.
#   Linux:   grphx, lib/ with the Slang libraries, shaders/. Vulkan comes with the GPU driver.
#   macOS:   grphx.app, with Slang, the Vulkan loader and MoltenVK (macOS has no Vulkan) in
#            Contents/Frameworks and the shaders in Contents/Resources.
# Each package has a README.txt for players at the top, and the licenses of everything in it in
# licenses/ (inside Contents/Resources on macOS).
#
# Everything is in the "grphx" component: install with --component grphx, as some dependencies
# install their own headers and libraries otherwise.

if(NOT GRPHX_PORTABLE)
    return()
endif()

file(TO_CMAKE_PATH "$ENV{VULKAN_SDK}" _sdk) # forward slashes: it ends up in install scripts
set(CMAKE_INSTALL_DEFAULT_COMPONENT_NAME grphx)

# Installs each library under its own name as a real file: the SDK's libraries are often
# symlinks to versioned files, and the executable may refer to either name.
function(_grphx_install_libraries destination)
    foreach(_library IN LISTS ARGN)
        file(REAL_PATH "${_library}" _real)
        get_filename_component(_name "${_library}" NAME)
        install(FILES "${_real}" DESTINATION "${destination}" RENAME "${_name}")
    endforeach()
endfunction()

if(APPLE)
    set(_contents "grphx.app/Contents")
    set(_resources "${_contents}/Resources")
    set(_licenses "${_resources}/licenses")
    set_target_properties(grphx PROPERTIES
        MACOSX_BUNDLE ON
        MACOSX_BUNDLE_BUNDLE_NAME "grphx"
        MACOSX_BUNDLE_GUI_IDENTIFIER "io.github.grphx"
        INSTALL_RPATH "@executable_path/../Frameworks")
    install(TARGETS grphx BUNDLE DESTINATION .)
    install(DIRECTORY shaders/ DESTINATION "${_resources}/shaders" FILES_MATCHING PATTERN "*.slang")

    file(GLOB _libraries
        "${_sdk}/lib/libslang*.dylib"
        "${_sdk}/lib/libvulkan.1*.dylib"
        "${_sdk}/lib/libMoltenVK.dylib")
    _grphx_install_libraries("${_contents}/Frameworks" ${_libraries})

    # The Vulkan loader looks for drivers inside the app bundle too: point it at our MoltenVK.
    file(READ "${_sdk}/share/vulkan/icd.d/MoltenVK_icd.json" _icd)
    string(REGEX REPLACE "\"library_path\" *: *\"[^\"]*\""
        "\"library_path\": \"../../../Frameworks/libMoltenVK.dylib\"" _icd "${_icd}")
    file(WRITE "${CMAKE_BINARY_DIR}/package/MoltenVK_icd.json" "${_icd}")
    install(FILES "${CMAKE_BINARY_DIR}/package/MoltenVK_icd.json"
        DESTINATION "${_resources}/vulkan/icd.d")
elseif(WIN32)
    set(_licenses "licenses")
    install(TARGETS grphx RUNTIME DESTINATION .)
    install(DIRECTORY shaders/ DESTINATION shaders FILES_MATCHING PATTERN "*.slang")
    file(GLOB _libraries "${_sdk}/Bin/slang*.dll")
    install(FILES ${_libraries} DESTINATION .)
    # The MSVC runtime next to the executable, so no redistributable needs installing.
    set(CMAKE_INSTALL_SYSTEM_RUNTIME_DESTINATION .)
    set(CMAKE_INSTALL_SYSTEM_RUNTIME_COMPONENT grphx)
    include(InstallRequiredSystemLibraries)
else()
    set(_licenses "licenses")
    set_target_properties(grphx PROPERTIES INSTALL_RPATH "$ORIGIN/lib")
    # Distributions ship older C++ runtimes than the GCC we build with.
    target_link_options(grphx PRIVATE -static-libstdc++ -static-libgcc)
    install(TARGETS grphx RUNTIME DESTINATION .)
    install(DIRECTORY shaders/ DESTINATION shaders FILES_MATCHING PATTERN "*.slang")
    file(GLOB _libraries "${_sdk}/lib/libslang*.so*")
    _grphx_install_libraries(lib ${_libraries})
endif()

# The motion and the levels (the game can't start without its level files).
if(APPLE)
    set(_assets "${_resources}/assets")
else()
    set(_assets assets)
endif()
install(FILES assets/motion/locomotion.glb DESTINATION "${_assets}/motion")
install(FILES assets/library.json DESTINATION "${_assets}")
install(DIRECTORY assets/levels/ DESTINATION "${_assets}/levels" FILES_MATCHING PATTERN "*.json")

# Licenses: the game's own, every library built in from source, and a notice for the Vulkan SDK
# components (their license text, Apache-2.0, is added by the release workflow).
install(FILES LICENSE DESTINATION "${_licenses}" RENAME "grphx-LICENSE.txt")
install(FILES docs/PACKAGE_README.txt DESTINATION . RENAME "README.txt") # beside grphx.app too
install(FILES docs/THIRD_PARTY.md DESTINATION "${_licenses}")
# DLSS (cmake/Dlss.cmake): NVIDIA's library next to the executable, under NVIDIA's license.
if(TARGET dlss_sdk)
    install(FILES "${DLSS_RUNTIME}" DESTINATION .)
    install(FILES "${DLSS_SDK_DIR}/LICENSE.txt" DESTINATION "${_licenses}"
        RENAME "NVIDIA-DLSS-LICENSE.txt")
endif()
file(GLOB _dependency_licenses
    "${FETCHCONTENT_BASE_DIR}/*-src/LICENSE*"
    "${FETCHCONTENT_BASE_DIR}/*-src/copying*"
    "${FETCHCONTENT_BASE_DIR}/*-src/COPYING*")
foreach(_license IN LISTS _dependency_licenses)
    get_filename_component(_source "${_license}" DIRECTORY)
    get_filename_component(_dependency "${_source}" NAME)
    string(REGEX REPLACE "-src$" "" _dependency "${_dependency}")
    install(FILES "${_license}" DESTINATION "${_licenses}" RENAME "${_dependency}-LICENSE.txt")
endforeach()
