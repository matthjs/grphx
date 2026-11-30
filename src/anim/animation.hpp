#pragma once

#include "gfx/mesh.hpp"

#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>

#include <filesystem>
#include <string>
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
    std::vector<AnimationChannel> channels;
};

// One entry of the joint palette: the final skinning matrix is global(node) * inverseBind.
struct PaletteEntry
{
    int       node = 0;
    glm::mat4 inverseBind{1.0f};
};

// An animated character: mesh + node hierarchy + animation clips.
// Rigid parts attached to nodes are treated as skinned with a single joint, so one shader handles
// both.
struct SkinnedModel
{
    gfx::MeshData              mesh;
    std::vector<int>           parents; // per node, -1 for roots
    std::vector<int>           order;   // nodes sorted so parents come before children
    Pose                       restPose;
    std::vector<PaletteEntry>  palette;
    std::vector<AnimationClip> clips;
    // scales/offsets the model to stand on y=0 with a sensible height
    glm::mat4 rootFix{1.0f};

    int findClip(std::string_view name) const;
};

SkinnedModel loadSkinnedModel(std::filesystem::path const &path, float targetHeight);
// Sets rootFix so the model stands on y = 0 with the given height (measured in its idle pose).
void fitToHeight(SkinnedModel &model, float targetHeight);

// Writes the clip's values at `time` into `pose` (nodes without channels keep their value).
void sampleClip(AnimationClip const &clip, float time, Pose &pose);
// out = mix(a, b, t)
void blendPoses(Pose const &a, Pose const &b, float t, Pose &out);
// Computes the skinning matrices for every palette entry.
void computePalette(SkinnedModel const &model, Pose const &pose, std::vector<glm::mat4> &out);

} // namespace grphx
