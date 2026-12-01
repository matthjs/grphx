#include "anim/retarget.hpp"

#include <glm/gtc/constants.hpp>
#include <glm/gtc/matrix_transform.hpp>

#include <array>
#include <cmath>
#include <format>
#include <optional>

namespace grphx
{

namespace
{

// The humanoid bones that are animated, each with the bone its direction points to.
struct Chain
{
    char const *bone;
    char const *child; // nullptr: no direction (keep the rest orientation)
};

constexpr std::array<Chain, 13> kChains{{
    {"hips", "spine"},
    {"spine", "head"},
    {"head", nullptr},
    {"leftUpperArm", "leftLowerArm"},
    {"leftLowerArm", "leftHand"},
    {"rightUpperArm", "rightLowerArm"},
    {"rightLowerArm", "rightHand"},
    {"leftUpperLeg", "leftLowerLeg"},
    {"leftLowerLeg", "leftFoot"},
    {"rightUpperLeg", "rightLowerLeg"},
    {"rightLowerLeg", "rightFoot"},
    // Not animated themselves, but needed for directions and proportions.
    {"leftFoot", nullptr},
    {"rightFoot", nullptr},
}};

glm::mat4 localMatrix(NodePose const &pose)
{
    return glm::translate(glm::mat4(1.0f), pose.translation) * glm::mat4_cast(pose.rotation) *
        glm::scale(glm::mat4(1.0f), pose.scale);
}

// Model-space transforms of every node in a pose.
struct ModelSpace
{
    std::vector<glm::mat4> matrices;
    std::vector<glm::quat> rotations;
};

ModelSpace modelSpace(SkinnedModel const &model, Pose const &pose)
{
    ModelSpace result{
        std::vector<glm::mat4>(pose.size(), glm::mat4(1.0f)),
        std::vector<glm::quat>(pose.size(), glm::quat(1.0f, 0.0f, 0.0f, 0.0f))};
    for (int const node : model.order)
    {
        auto const idx = static_cast<size_t>(node);
        int const parent = model.parents[idx];
        if (parent < 0)
        {
            result.matrices[idx] = localMatrix(pose[idx]);
            result.rotations[idx] = pose[idx].rotation;
            continue;
        }
        auto const parentIdx = static_cast<size_t>(parent);
        result.matrices[idx] = result.matrices[parentIdx] * localMatrix(pose[idx]);
        result.rotations[idx] = glm::normalize(result.rotations[parentIdx] * pose[idx].rotation);
    }
    return result;
}

std::optional<int> humanBone(SkinnedModel const &model, char const *name)
{
    auto const found = model.humanBones.find(name);
    if (found == model.humanBones.end())
        return std::nullopt;
    return found->second;
}

glm::vec3 position(ModelSpace const &space, int node)
{
    glm::vec3 const translation(space.matrices[static_cast<size_t>(node)][3]);
    return translation;
}

// The shortest rotation turning direction `from` into direction `to` (both unit length).
glm::quat rotationBetween(glm::vec3 from, glm::vec3 to)
{
    float const cosine = glm::dot(from, to);
    if (cosine > 0.9999f)
        return {1.0f, 0.0f, 0.0f, 0.0f};
    if (cosine < -0.9999f)
    {
        glm::vec3 axis = glm::cross(glm::vec3(1.0f, 0.0f, 0.0f), from);
        if (glm::length(axis) < 1e-3f)
            axis = glm::cross(glm::vec3(0.0f, 1.0f, 0.0f), from);
        return glm::angleAxis(glm::pi<float>(), glm::normalize(axis));
    }
    glm::vec3 const axis = glm::cross(from, to);
    glm::quat const rotation(1.0f + cosine, axis.x, axis.y, axis.z);
    return glm::normalize(rotation);
}

} // namespace

std::expected<Retarget, std::string>
Retarget::create(SkinnedModel const &source, SkinnedModel const &target)
{
    for (Chain const &chain : kChains)
        for (char const *bone : {chain.bone, chain.child})
            if (bone and not humanBone(target, bone))
                return std::unexpected(std::format("the model has no '{}' bone", bone));
    if (not humanBone(source, "hips"))
        return std::unexpected("the source model has no 'hips' bone");
    // Present in both now (checked above).
    auto const targetNode = [&](char const *name) { return target.humanBones.at(name); };

    Retarget retarget;
    ModelSpace const sourceRest = modelSpace(source, source.restPose);
    ModelSpace const targetRest = modelSpace(target, target.restPose);
    retarget.d_sourceRest = sourceRest.rotations;

    // Facing: the source's left side is +x. A target whose left arm is at -x faces the other way.
    float const leftSide = position(targetRest, targetNode("leftUpperArm")).x -
        position(targetRest, targetNode("rightUpperArm")).x;
    retarget.d_facing = leftSide < 0.0f
        ? glm::angleAxis(glm::pi<float>(), glm::vec3(0.0f, 1.0f, 0.0f))
        : glm::quat(1.0f, 0.0f, 0.0f, 0.0f);

    // Bone directions in the rest poses, in source space.
    auto const sourceDirection = [&](Chain const &chain) -> std::optional<glm::vec3>
    {
        std::optional<int> const bone = humanBone(source, chain.bone);
        std::optional<int> const child =
            chain.child ? humanBone(source, chain.child) : std::nullopt;
        if (not bone or not child)
            return std::nullopt;
        return glm::normalize(position(sourceRest, *child) - position(sourceRest, *bone));
    };
    auto const targetDirection = [&](Chain const &chain) -> std::optional<glm::vec3>
    {
        if (not chain.child)
            return std::nullopt;
        glm::vec3 const offset = position(targetRest, targetNode(chain.child)) -
            position(targetRest, targetNode(chain.bone));
        return retarget.d_facing * glm::normalize(offset);
    };

    retarget.d_linkOfTarget.assign(target.restPose.size(), -1);
    std::optional<glm::vec3> previousSourceDirection;
    for (Chain const &chain : kChains)
    {
        std::optional<int> const sourceBone = humanBone(source, chain.bone);
        if (not sourceBone)
            continue; // e.g. the mannequin has no feet: they follow the shins
        int const targetBone = targetNode(chain.bone);

        // A source bone without a child (the mannequin's forearm) continues its parent's line.
        std::optional<glm::vec3> fromDirection = sourceDirection(chain);
        if (not fromDirection and chain.child)
            fromDirection = previousSourceDirection;
        previousSourceDirection = fromDirection;
        std::optional<glm::vec3> const toDirection = targetDirection(chain);

        glm::quat align(1.0f, 0.0f, 0.0f, 0.0f); // maps the source direction onto the target's
        if (fromDirection and toDirection)
            align = rotationBetween(*fromDirection, *toDirection);
        glm::quat const targetRestRotation =
            retarget.d_facing * targetRest.rotations[static_cast<size_t>(targetBone)];
        retarget.d_linkOfTarget[static_cast<size_t>(targetBone)] =
            static_cast<int>(retarget.d_links.size());
        retarget.d_links.push_back(
            {*sourceBone, targetBone, glm::normalize(glm::inverse(align) * targetRestRotation)});
    }

    // Hips movement (bobbing, crouching) scales with the leg length.
    retarget.d_sourceHips = source.humanBones.at("hips");
    retarget.d_targetHips = targetNode("hips");
    float const sourceHeight = position(sourceRest, retarget.d_sourceHips).y;
    float const targetHeight = position(targetRest, retarget.d_targetHips).y -
        position(targetRest, targetNode("leftFoot")).y;
    retarget.d_hipsScale = targetHeight / std::max(sourceHeight, 1e-4f);
    int const hipsParent = target.parents[static_cast<size_t>(retarget.d_targetHips)];
    glm::mat3 const parentRest = hipsParent < 0
        ? glm::mat3(1.0f)
        : glm::mat3(targetRest.matrices[static_cast<size_t>(hipsParent)]);
    retarget.d_toHipsParent =
        glm::inverse(parentRest) * glm::mat3_cast(glm::inverse(retarget.d_facing));
    return retarget;
}

Pose Retarget::apply(
    SkinnedModel const &source, SkinnedModel const &target, Pose const &sourcePose) const
{
    ModelSpace const sourceNow = modelSpace(source, sourcePose);

    Pose pose = target.restPose;
    std::vector<glm::quat> rotations(pose.size(), glm::quat(1.0f, 0.0f, 0.0f, 0.0f));
    for (int const node : target.order)
    {
        auto const idx = static_cast<size_t>(node);
        int const parent = target.parents[idx];
        glm::quat const parentRotation =
            parent < 0 ? d_facing : rotations[static_cast<size_t>(parent)];
        int const link = d_linkOfTarget[idx];
        if (link < 0)
        {
            rotations[idx] = glm::normalize(parentRotation * pose[idx].rotation);
            // A root has no parent: its local rotation is the model-space rotation, including
            // d_facing. Writing it back keeps the facing when computePalette rebuilds the pose.
            pose[idx].rotation = parent < 0
                ? rotations[idx]
                : glm::normalize(glm::inverse(parentRotation) * rotations[idx]);
            continue;
        }
        // The source bone's rotation away from its rest pose, applied to the aligned target bone.
        Link const &l = d_links[static_cast<size_t>(link)];
        auto const sourceIdx = static_cast<size_t>(l.source);
        glm::quat const change =
            sourceNow.rotations[sourceIdx] * glm::inverse(d_sourceRest[sourceIdx]);
        rotations[idx] = glm::normalize(change * l.restOffset);
        pose[idx].rotation = parent < 0
            ? rotations[idx]
            : glm::normalize(glm::inverse(parentRotation) * rotations[idx]);
    }

    // Hips offset from the rest position (in the source's parent frame, here its model space).
    auto const sourceHips = static_cast<size_t>(d_sourceHips);
    glm::vec3 const offset =
        sourcePose[sourceHips].translation - source.restPose[sourceHips].translation;
    auto const targetHips = static_cast<size_t>(d_targetHips);
    pose[targetHips].translation += d_toHipsParent * (offset * d_hipsScale);
    return pose;
}

} // namespace grphx
