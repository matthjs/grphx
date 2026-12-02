# NVIDIA DLSS (Super Resolution and DLAA) through the NGX SDK, github.com/NVIDIA/DLSS.
#
# Off by default: the SDK is NVIDIA's, under the NVIDIA RTX SDK license (LICENSE.txt in the SDK),
# which whoever downloads or uses it accepts. With GRPHX_DLSS=ON, configuring downloads only the
# files grphx needs, at a pinned version and checked against their SHA-256, into the build folder
# (they are never committed). The game then copies the DLSS library next to the executable, and
# release packages ship it with NVIDIA's license. Windows and Linux on x86-64 only: DLSS needs an
# NVIDIA RTX GPU and has no macOS version.

option(GRPHX_DLSS "Download the NVIDIA DLSS SDK and build DLSS in (NVIDIA RTX SDK license)" OFF)

if(NOT GRPHX_DLSS)
    return()
endif()
if(NOT CMAKE_SYSTEM_PROCESSOR MATCHES "AMD64|x86_64" OR NOT (WIN32 OR CMAKE_SYSTEM_NAME STREQUAL "Linux"))
    message(WARNING "GRPHX_DLSS: DLSS exists only for Windows and Linux on x86-64; building without it")
    return()
endif()

set(_dlss_version 310.9.16)
set(_dlss_url "https://raw.githubusercontent.com/NVIDIA/DLSS/v${_dlss_version}")
set(DLSS_SDK_DIR "${CMAKE_BINARY_DIR}/dlss-sdk-${_dlss_version}")

# Path in the SDK, then its SHA-256.
set(_dlss_files
    include/nvsdk_ngx.h dc38e7467cf415379c9d12ae1b6e4a494c453ed92720fb53e92aecb523e7b848
    include/nvsdk_ngx_defs.h ea23f33497cd274860d1c25a97644fce807dcb0037c594547203343103fad03e
    include/nvsdk_ngx_params.h 943bc8cc5cdae03b6303016fbad3183636f2335ae27a2d18776798c3b4efabbc
    include/nvsdk_ngx_helpers_vk.h c192bff72138f12f770db48e12c1d8f712dfc81ea0e8e055ebb27d8dd1b31623
    include/nvsdk_ngx_vk.h 2d364ce7132881eb669e9498fd570d74cba563b1fbebc82c235f8e1ad2dd8b6d
    include/nvsdk_ngx_defs_vk.h 0a24d0861ace7d6b9362a67b7f08bea1b33ea123c5ce730b19133de8a891d031
    LICENSE.txt d4216e39ebef5f9b50a6712ebb37beeb5379862a67733a9999c651f21592aaf0)
if(WIN32)
    list(APPEND _dlss_files
        lib/Windows_x86_64/x64/nvsdk_ngx_d.lib bc43df9ec032004fde681d3e3afd01cde239e03a0125b822e88674c84287f99c
        lib/Windows_x86_64/x64/nvsdk_ngx_d_dbg.lib 3f804d50b0323baa2c4976c4c94e2454c4a3f9c6c04e7d1f2302392d5add0009
        lib/Windows_x86_64/rel/nvngx_dlss.dll d00b5b0ab29c3ca101b70c3a5ecb3a01b7ef33766a3383a28a18623083e6123e)
    set(DLSS_RUNTIME "${DLSS_SDK_DIR}/lib/Windows_x86_64/rel/nvngx_dlss.dll")
else()
    list(APPEND _dlss_files
        lib/Linux_x86_64/libnvsdk_ngx.a d3c50bb0d9624fc35e502a8e929b8fc1e2b505017ebdb84c0d5b627e11a235df
        lib/Linux_x86_64/rel/libnvidia-ngx-dlss.so.${_dlss_version} 30982c937afed85c96b8d313323de9a650a2eec6de1bb0f714b21750f4ce98f6)
    set(DLSS_RUNTIME "${DLSS_SDK_DIR}/lib/Linux_x86_64/rel/libnvidia-ngx-dlss.so.${_dlss_version}")
endif()

# A file whose hash already matches is not downloaded again.
while(_dlss_files)
    list(POP_FRONT _dlss_files _path _hash)
    if(NOT EXISTS "${DLSS_SDK_DIR}/${_path}")
        message(STATUS "DLSS SDK ${_dlss_version}: downloading ${_path}")
    endif()
    file(DOWNLOAD "${_dlss_url}/${_path}" "${DLSS_SDK_DIR}/${_path}"
        EXPECTED_HASH SHA256=${_hash} TLS_VERIFY ON)
endwhile()

add_library(dlss_sdk INTERFACE)
target_include_directories(dlss_sdk SYSTEM INTERFACE "${DLSS_SDK_DIR}/include")
target_compile_definitions(dlss_sdk INTERFACE GRPHX_DLSS) # see src/gfx/dlss.cpp
if(WIN32)
    # The import library matching the dynamic C runtime (/MD, or /MDd for debug builds).
    set(_dlss_lib "${DLSS_SDK_DIR}/lib/Windows_x86_64/x64")
    target_link_libraries(dlss_sdk INTERFACE
        "$<IF:$<CONFIG:Debug>,${_dlss_lib}/nvsdk_ngx_d_dbg.lib,${_dlss_lib}/nvsdk_ngx_d.lib>")
else()
    target_link_libraries(dlss_sdk INTERFACE
        "${DLSS_SDK_DIR}/lib/Linux_x86_64/libnvsdk_ngx.a" ${CMAKE_DL_LIBS})
endif()

# Links DLSS into `target` and puts the DLSS library next to its executable, where NGX looks.
function(dlss_add_to target)
    target_link_libraries(${target} PRIVATE dlss_sdk)
    add_custom_command(TARGET ${target} POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different "${DLSS_RUNTIME}" "$<TARGET_FILE_DIR:${target}>"
        VERBATIM)
endfunction()
