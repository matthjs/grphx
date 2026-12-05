#pragma once

#include "anim/emote_manifest.hpp"

#include <glm/glm.hpp>

#include <filesystem>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace grphx
{

// A change to one material of a model.
struct MaterialOverride
{
    // humanoid bone, or "none" for authored weights
    std::optional<std::string>           skinRegion;
    std::optional<glm::vec4>             color;             // replaces the base colour factor
    glm::vec4                            tint{1.0f};        // multiplies the base colour factor
    std::optional<std::filesystem::path> texture;           // replaces the base colour texture
    bool                                 noTexture = false; // drops the base colour texture
    std::optional<float>                 cutoff;            // alpha test threshold, 0 = opaque
};

// Scales the spring bones (hair, skirts, soft tissue) whose joint names contain `match`.
struct SpringOverride
{
    std::string match;            // empty: every chain
    float       stiffness = 1.0f; // multiplies how strongly a joint returns to its rest pose
    float       drag = 1.0f;      // multiplies how quickly motion dies out
    float       gravity = 1.0f;   // multiplies how strongly it hangs down
};

// Changes the game makes to a model as it loads it, read from a file next to the model named
// after it plus ".json" (Foo.vrm.json). The model file itself stays untouched. Names are as the
// model has them; `grphx --inspect-model` lists them.
// MSVC's map move can allocate and throw, yet the move the compiler generates for this struct is
// noexcept, which is exactly what the check reports.
// NOLINTNEXTLINE(bugprone-exception-escape): no member move can throw under the standard library.
struct ModelOverrides
{
    std::optional<std::string>                                skinMaterial;
    std::filesystem::path                                     path; // the file, if it exists
    std::vector<std::string>                                  hide; // nodes, meshes, materials
    std::map<std::string, MaterialOverride, std::less<>>      materials;
    std::map<std::string, std::filesystem::path, std::less<>> images; // name or index -> PNG
    std::map<std::string, glm::vec3, std::less<>>             boneScales; // bone -> scale
    std::vector<SpringOverride>                               springs;
    std::map<std::string, EmoteTweak, std::less<>>            emotes; // emote name -> tweak
    std::vector<std::string>                                  errors; // bad keys or values
};

// Where the overrides of a model live: its path plus ".json".
std::filesystem::path overridesPath(std::filesystem::path const &model);

// The overrides of a model, or of one of its variants: the file's top level, with the variant's
// keys on top (hide and springs add to the top level's, the others replace entries by name).
// Without a file the result is empty; problems are listed in `errors`.
ModelOverrides
loadModelOverrides(std::filesystem::path const &model, std::string_view variant = {});

// The variants an overrides file offers, each shown as another character.
std::vector<std::string> modelVariants(std::filesystem::path const &model);

} // namespace grphx
