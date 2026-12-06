#pragma once

#include <glm/glm.hpp>

#include <filesystem>
#include <span>
#include <string>
#include <vector>

namespace grphx
{

struct SkinnedModel;

// Only the springs animate garments. The other values keep the menu and option plumbing for a
// future cloth method; nothing selects them now.
enum class GarmentMotion
{
    Springs,
    BoneCloth,
    MeshCloth,
};

struct SpringCollider
{
    int       node = -1;
    glm::vec3 offset{0.0f};
    glm::vec3 tail{0.0f}; // same as offset for a sphere
    float     radius = 0.0f;
};

struct SpringJoint
{
    int       node = -1;
    glm::vec3 tail{0.0f}; // rest offset in this joint's local frame
    glm::vec3 gravity{0.0f};
    float     stiffness = 1.0f;
    float     drag = 0.5f;
    float     radius = 0.0f;
};

struct SpringChain
{
    int                      center = -1;
    bool                     hair = false;
    bool                     upperBody = false; // soft tissue of the upper body
    bool                     tissue = false;    // soft tissue of the lower body
    float                    bendLimit = 0.26f; // cosine of the largest bend from rest
    float                    depth = 0.0f;      // soft tissue: rest length of the chain
    std::vector<SpringJoint> joints;
    std::vector<size_t>      colliders;
    // Per joint, collider and point along the joint (in that order): how much of their
    // combined radius they keep apart in the rest pose. Garments are often modelled
    // overlapping their colliders.
    std::vector<float> restClearance;
};

struct VrmRig
{
    std::vector<SpringCollider> colliders;
    std::vector<SpringChain>    springs;
    std::vector<int>            outfitContactNodes;
};

// The facial expressions the renderer can show, each baked into its own vertex offset.
enum class Expression
{
    Blink,
    Relaxed,
    Mouth, // open, as when saying "aa"
};

struct ExpressionBind
{
    int        mesh = -1; // VRM 0.x selects a mesh; VRM 1.0 selects a node
    int        node = -1;
    size_t     target = 0;
    float      weight = 0.0f;
    Expression expression = Expression::Blink;
};

// Reads VRM extensions alongside fastgltf's standard glTF data.
std::vector<ExpressionBind> loadVrmRig(
    SkinnedModel &model,
    std::filesystem::path const &path,
    std::span<std::string const> names,
    std::span<int const> firstChildren);

} // namespace grphx
