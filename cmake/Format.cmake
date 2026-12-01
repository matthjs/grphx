# `format` target: clang-format, then the layout fix-up from tools/format_fixup.cpp (see AGENTS.md).

file(TO_CMAKE_PATH "$ENV{ProgramFiles}" _program_files)
# Homebrew's LLVM is keg-only, so it is not on the PATH by default on macOS.
find_program(CLANG_FORMAT_EXE clang-format HINTS
    "${_program_files}/LLVM/bin" "C:/Program Files/LLVM/bin"
    "/opt/homebrew/opt/llvm/bin" "/usr/local/opt/llvm/bin")

add_executable(grphx-format-fixup tools/format_fixup.cpp)

if(CLANG_FORMAT_EXE)
    file(GLOB_RECURSE GRPHX_FORMAT_FILES CONFIGURE_DEPENDS
        ${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/src/*.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/tools/*.cpp)

    add_custom_target(format
        COMMAND ${CLANG_FORMAT_EXE} -i ${GRPHX_FORMAT_FILES}
        COMMAND grphx-format-fixup ${GRPHX_FORMAT_FILES}
        DEPENDS grphx-format-fixup
        WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
        COMMENT "Formatting sources"
        VERBATIM)
else()
    message(STATUS "clang-format not found: the format target is unavailable")
endif()
