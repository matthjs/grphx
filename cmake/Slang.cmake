# Locates the Slang shader compiler library that ships with the Vulkan SDK
# and defines the imported target Slang::Slang.

set(_slang_hints "$ENV{VULKAN_SDK}")

find_path(SLANG_INCLUDE_DIR slang.h
    HINTS ${_slang_hints}
    PATH_SUFFIXES Include/slang include/slang include
    REQUIRED)

find_library(SLANG_LIBRARY slang
    HINTS ${_slang_hints}
    PATH_SUFFIXES Lib lib
    REQUIRED)

add_library(Slang::Slang UNKNOWN IMPORTED)
set_target_properties(Slang::Slang PROPERTIES
    IMPORTED_LOCATION "${SLANG_LIBRARY}"
    INTERFACE_INCLUDE_DIRECTORIES "${SLANG_INCLUDE_DIR}")

# On Windows the Slang DLLs must sit next to the executable.
function(slang_copy_runtime target)
    if(WIN32)
        file(GLOB _slang_dlls "$ENV{VULKAN_SDK}/Bin/slang*.dll")
        foreach(_dll IN LISTS _slang_dlls)
            add_custom_command(TARGET ${target} POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different "${_dll}" "$<TARGET_FILE_DIR:${target}>"
                VERBATIM)
        endforeach()
    endif()
endfunction()
