# AGENTS.md

Instructions for anyone (human or AI agent) writing code in this repository. Read this before
changing anything. The rules are strict: code that violates them is not finished.

## Project

grphx: a fast third-person movement game in a stylized meadow, and a playground for modern
real-time graphics. See `docs/DESIGN.md` for the design and roadmap, `docs/engine/` for how the
engine, its graphics pipeline and shaders work (with the maths), `README.md` for building and
controls.

- C++23, Vulkan 1.4, Slang shaders, CMake presets + Ninja + FetchContent
- Platforms: Windows (primary), macOS (MoltenVK), Linux. Never break the other platforms.
- Libraries: SDL3, GLM, VMA, vk-bootstrap, Dear ImGui, Tracy, Jolt Physics, fastgltf, stb,
  meshoptimizer

**Animations and emotes:** read `docs/engine/13-emotes-and-models.md` first. Emotes are data
(`assets/motion/emotes.json`), not code. Check them with `grphx --emote <name> --contact-sheet
<file.png>` (an image to look at) and `grphx --check-emote <name>` (a report). Add the contacts
the check suggests (hands on the body, feet on the ground) so the emote fits every character's
build, then run `grphx --check-model all` to see it on every character. Don't hand-write poses
in C++.

**Character models:** read `docs/engine/13-emotes-and-models.md` first. Inspect a model with `grphx
--inspect-model <name>`, look at it with `grphx --character <name> --model-sheet <file.png>`,
check it with `grphx --check-model <name>`, and change it with an override file (`<model>.json`,
no code) or `tools/blender_vrm.py` (edits the file in Blender, headless).

**Animation code:** `src/anim/README.md` maps the animation, retargeting, emote fitting, garment
binding and check code before you change it.

## Before you finish

1. **Build without warnings.** Warnings are errors (`/W4 /WX`, `-Wall -Wextra -Wpedantic -Werror`).
2. **Format:** `tools\format.bat` (or the VS Code task "Format"). This runs clang-format and then
   our own formatter, `tools/format_fixup.cpp`, which enforces what clang-format cannot: the class
   layout, member alignment and brace removal. Plain clang-format alone does **not** produce the
   correct layout, so format-on-save is disabled.
3. **Lint:** `tools\tidy.bat` (clang-tidy, also shown live in VS Code through clangd). It must
   report nothing for our code. Suppress a finding only with `// NOLINT(check): reason`.
4. **Run it:** `grphx --validation --autopilot --frames 600` must finish without Vulkan
   validation errors.
5. **Commit messages:** plain and descriptive. Never mention AI tools or add co-author lines.

## Layout

- 4 spaces per level, no tabs. Maximum line width **100 columns**.
- **Allman braces:** the opening brace goes on its own line, for namespaces, classes, functions and
  blocks.
- **Spaces:** after `if`, `for`, `while`, `switch`; none between a function name or cast and `(`:
  `if (x == y)`, `fun(x)`, `static_cast<int>(x)`. No spaces just inside parentheses.
- **No braces around a single statement**, including `if`/`else` branches and loop bodies.
- One statement per line; no short `if` bodies on the condition's line.
- Flat `else if` ladders. Prefer early exit. No `else` after `return`, `break`, `continue` or
  `throw`.
- **Constructor initialisers:** the colon ends the signature line, one initialiser per line:

  ```cpp
  Person::Person(std::string const &name, size_t mass) :
      d_name(name),
      d_mass(mass)
  {}
  ```

### Classes and structs

```cpp
class ShaderCompiler
{
    slang::IGlobalSession *d_session = nullptr;   // data first, no label (private by default)
    std::filesystem::path  d_directory;

    public:
        explicit ShaderCompiler(std::filesystem::path directory);

        bool shadersChanged();
        std::filesystem::path const &directory() const;

    private:
        std::filesystem::file_time_type newestShaderTime() const;
};

struct GraphicsPipelineDesc
{
    Spirv const *vertex = nullptr;
    VkFormat     colorFormat = VK_FORMAT_UNDEFINED;
};
```

- **Order in a class:** private data members first, without a label. Then `public:` with
  constructors, destructor and the interface. Then `private:` with private member functions and
  nested helper types.
- **Indentation:** unlabelled members at one level (4 spaces). Access labels at one level (4
  spaces). Everything below a label at two levels (8 spaces).
- **Structs** are plain data, usually without labels: members at one level.
- Member declarations are **column-aligned** (types, names, trailing comments). Local variables
  inside functions are **not** aligned.

## Spelling and naming

- **`not`, `and`, `or`** instead of `!`, `&&`, `||` (preprocessor conditions excepted).
- **East const:** `std::string const &name`, `char const *text`, `int const count`.
- `&` and `*` bind to the name: `Context &context`, `void *mapped`.
- **Data members:** `d_name`. **Static data members:** `s_name`. Public members of plain structs
  have no prefix.
- **Constants** (`constexpr`, global constants): `kName`.
- Types (classes, structs, enums) in `PascalCase`; functions, variables and parameters in
  `camelCase`; enumerators in `PascalCase`; namespaces in `lower_case`.
- **Accessors without `get`:** `size()`, not `getSize()`. Setters: overload one `set...` name
  rather than inventing a name per variant.
- One variable per declaration, defined as close as possible to its first use.
- **`auto`** only when the type is already visible on the same line (`static_cast<T>`,
  `std::make_unique<T>`, iterators, structured bindings); otherwise write the type.
- **Loop indices** are `size_t` named `idx` (or a meaningful name, never `i`). Exceptions: values
  stored as 32-bit vertex indices stay `uint32_t`; glm vector components use `glm::length_t`.
- `enum class` for categories. `nullptr`, never `NULL` or `0` for pointers.

## Macros

No `#define` for constants or for anything a function, template or `constexpr` can do. Macros are
allowed only where the language has no alternative:

- library configuration (`VMA_IMPLEMENTATION`, `STB_IMAGE_WRITE_IMPLEMENTATION`)
- platform and build switches (`_WIN32`, `NDEBUG`)
- capturing source text (`VK_CHECK` reports the failing expression)
- libraries whose API is macros (Tracy: `ZoneScoped`, `FrameMark`)

Every macro gets a comment explaining why it must be a macro. Use `#pragma once`, not include
guards.

## Functions and parameters

- Primitive types by value, not `const`: `void resize(int width)`.
- Class types by `const &` when only read; by value when the function needs its own copy.
- Prefer returning values (structs, `std::expected`, `std::optional`) over output parameters. When
  an output parameter is needed (for example for performance), it is a non-const reference and comes
  first.
- Rvalue references only for functions that take over data.
- Member functions that don't modify the object are `const`.
- Keep functions short with one clear task.

## Files

- One class per `.hpp` + `.cpp` pair, named after the class in lower_snake_case
  (`ShaderCompiler` → `shader_compiler.hpp`). Small closely related types may share a header.
- Only trivial one-statement members are defined inline in the class; everything else goes in the
  `.cpp`.
- Include every header you use directly. Order: own header, project headers, library headers,
  standard headers, separated by blank lines.
- Directories by subsystem: `app/`, `core/`, `gfx/`, `physics/`, `anim/`, `level/`, `world/`,
  `game/`, `scene/`, `dev/`.

## Comments

- Explain **why** or what something means, never restate the code.
- Inside functions, prefer end-of-line comments. A short full-line comment may introduce a block
  when it doesn't fit at the end of a line.
- A class or non-obvious function gets a one- or two-line comment above it saying what it is for.

## Output

- `std::print` / `std::println` through `core/log.hpp` (`log::info`, `log::warn`, `log::error`,
  `fatal`). No `printf`, no `std::cout`.

## Shaders (Slang)

- Same layout rules where Slang allows them (Allman braces, 4 spaces, 100 columns). Slang has no
  `not`/`and`/`or`; use `!`, `&&`, `||` there.
- Structs shared with C++ must match the C++ definition exactly. Mind alignment: matrices and
  `float4`s are 16-byte aligned on the GPU (add explicit padding fields in C++; see `SkinnedPush`).
- Shaders hot-reload while the game runs; keep them compiling.

## Graphics rules

- Vulkan 1.4 core features: dynamic rendering, synchronization2, timeline semaphores, buffer device
  address, bindless descriptors (`gfx/bindless.hpp`). No render pass objects, no per-draw
  descriptor sets.
- Every feature beyond the portable core (ray tracing, mesh shaders, ...) must be optional, checked
  at startup, with a fallback that works on macOS (MoltenVK).
- Reverse-Z depth: clear to 0, compare `GREATER_OR_EQUAL`.
