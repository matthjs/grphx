#pragma once

#include "anim/bone_cloth_rig.hpp"
#include "anim/emote_manifest.hpp"
#include "anim/garment_layers.hpp"
#include "anim/mesh_cloth.hpp"
#include "anim/vrm.hpp"
#include "gfx/mesh.hpp"

#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>

#include <array>
#include <expected>
#include <filesystem>
#include <functional>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace grphx
{

// Local transform of one node (bone).
struct NodePose
{
    glm::vec3 translation{0.0f};
    glm::quat rotation{1.0f, 0.0f, 0.0f, 0.0f};
    glm::vec3 scale{1.0f};
};
using Pose = std::vector<NodePose>;

struct AnimationChannel
{
    enum class Path
    {
        Translation,
        Rotation,
        Scale
    };
    int                    node = 0;
    Path                   path = Path::Translation;
    bool                   step = false;
    std::vector<float>     times;
    std::vector<glm::vec4> values; // xyz for translation/scale, xyzw quaternion for rotation
};

struct AnimationClip
{
    std::string                   name;
    float                         duration = 0.0f;
    float                         speed = 0.0f; // a gait's travel per second, before rootFix
    std::vector<AnimationChannel> channels;
};

// One entry of the joint palette: the final skinning matrix is global(node) * inverseBind.
struct PaletteEntry
{
    int       node = 0;
    glm::mat4 inverseBind{1.0f};
};

// Humanoid bones are looked up by name constantly; hashing a view lets a literal or a string view
// find one without building a std::string first.
struct TransparentStringHash
{
    using is_transparent = void;

    size_t operator()(std::string_view text) const noexcept
    {
        return std::hash<std::string_view>{}(text);
    }
};

// Humanoid bone name -> node index.
using HumanBoneMap = std::unordered_map<std::string, int, TransparentStringHash, std::equal_to<>>;

// An animated character: mesh + node hierarchy + animation clips.
// Rigid parts attached to nodes are treated as skinned with a single joint, so one shader handles
// both.
// MSVC's unordered_map may throw when moved; models are only moved while loading.
// NOLINTNEXTLINE(bugprone-exception-escape)
struct SkinnedModel
{
    gfx::MeshData              mesh;
    std::vector<int>           parents;   // per node, -1 for roots
    std::vector<std::string>   nodeNames; // per node, as the file names them
    std::vector<int>           order;     // nodes sorted so parents come before children
    Pose                       restPose;
    std::vector<PaletteEntry>  palette;
    std::vector<AnimationClip> clips;
    // scales/offsets the model to stand on y=0 with a sensible height
    glm::mat4 rootFix{1.0f};
    // Textures; a vertex's texcoord.z holds 1 + its index here until the model is uploaded.
    std::vector<gfx::ImageData> images;
    // Humanoid bones ("hips", "leftUpperArm", ... as named by VRM) -> node index.
    HumanBoneMap humanBones;
    VrmRig       vrm;
    // Where each glTF primitive's vertices went, and which of them is the skin (SkinSurface).
    std::vector<PrimitiveRange> primitives;
    std::optional<size_t>       skinPrimitive;
    // Whether the vertices carry an upper- and a lower-body soft tissue size shape
    // (SoftTissue).
    std::array<bool, 2> tissueShapes{};
    // How this character plays emotes differently (its override file's "emotes").
    std::map<std::string, EmoteTweak, std::less<>> emoteTweaks;
    // The cloth of the garment's bone chains (a skirt, a coat); empty without them.
    BoneClothRig cloth;
    // The skirt/coat mesh simulated as cloth (what BoneCloth cannot fold); empty without one.
    ClothMesh meshCloth;

    int findClip(std::string_view name) const;
    std::optional<int> humanBone(std::string_view name) const;
};

// Assign each unlabelled node (-1) the label of its nearest labelled ancestor.
void inheritNodeLabels(std::span<int> labels, SkinnedModel const &model);

// The strongest skin influence and its skeleton node.
uint32_t dominantJoint(gfx::SkinnedVertex const &vertex);
int mainBone(SkinnedModel const &model, gfx::SkinnedVertex const &vertex);
std::vector<bool> drawnVertices(SkinnedModel const &model);
glm::mat4 blendedMatrix(std::span<glm::mat4 const> palette, glm::uvec4 joints, glm::vec4 weights);
std::vector<glm::vec3> skinVertices(
    SkinnedModel const &model,
    std::span<glm::mat4 const> palette,
    glm::mat4 const &toWorld = glm::mat4(1.0f));

// Loads a glTF / GLB / VRM character with its textures and humanoid bones, changed by the
// overrides next to it (see model_overrides.hpp), with those of `variant` on top. With
// `compressTextures` the textures come as BC7 mip chains (see gfx/texture_compression.hpp). With
// `paintBindings` it shows the body regions its garments bind to instead of its textures.
std::expected<SkinnedModel, std::string> loadSkinnedModel(
    std::filesystem::path const &path,
    float targetHeight,
    bool compressTextures = false,
    std::string_view variant = {},
    bool paintBindings = false);
// A glTF motion library can contain just an animated skeleton.
std::expected<SkinnedModel, std::string> loadMotionRig(std::filesystem::path const &path);
// Sets rootFix so the model stands on y = 0 with the given height (measured in its idle pose).
void fitToHeight(SkinnedModel &model, float targetHeight);

// Writes the clip's values at `time` into `pose` (nodes without channels keep their value).
void sampleClip(AnimationClip const &clip, float time, Pose &pose);
// The rest pose with the start of the "Idle" clip applied: the rest pose may be a T-pose.
Pose standingPose(SkinnedModel const &model);
// out = mix(a, b, t)
void blendPoses(Pose const &a, Pose const &b, float t, Pose &out);
glm::mat4 nodeMatrix(NodePose const &pose);
void computeNodeTransforms(
    SkinnedModel const &model, Pose const &pose, std::vector<glm::mat4> &out);
// Every node's transform in metres, after the model's root fix.
std::vector<glm::mat4> posedNodes(SkinnedModel const &model, Pose const &pose);
// Writes the skinning palette from model-space node transforms, before mesh cloth.
void paletteFromNodes(
    std::vector<glm::mat4> &out, SkinnedModel const &model, std::span<glm::mat4 const> nodes);
// Computes the skinning matrices for every palette entry.
void computePalette(SkinnedModel const &model, Pose const &pose, std::vector<glm::mat4> &out);

} // namespace grphx
