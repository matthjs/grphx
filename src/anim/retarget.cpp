#include "anim/retarget.hpp"

#include <glm/gtc/constants.hpp>
#include <glm/gtc/matrix_transform.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <format>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

namespace grphx
{

namespace
{

// The humanoid bones that are animated, each with the bone its direction points to.
struct Chain
{
    char const *bone;
    char const *child; // nullptr: no direction (keep the rest orientation)
    bool        optional = false;
};

constexpr std::array<Chain, 17> kChains{{
    {"hips", "spine"},
    {"spine", "head"},
    {"head", nullptr},
    {"leftShoulder", "leftUpperArm", true},
    {"leftUpperArm", "leftLowerArm"},
    {"leftLowerArm", "leftHand"},
    {"leftHand", "leftMiddleProximal", true},
    {"rightShoulder", "rightUpperArm", true},
    {"rightUpperArm", "rightLowerArm"},
    {"rightLowerArm", "rightHand"},
    {"rightHand", "rightMiddleProximal", true},
    {"leftUpperLeg", "leftLowerLeg"},
    {"leftLowerLeg", "leftFoot"},
    {"rightUpperLeg", "rightLowerLeg"},
    {"rightLowerLeg", "rightFoot"},
    // Not animated themselves, but needed for directions and proportions.
    {"leftFoot", nullptr},
    {"rightFoot", nullptr},
}};

// Model-space transforms of every node in a pose.
struct ModelSpace
{
    std::vector<glm::mat4> matrices;
    std::vector<glm::quat> rotations;
};

ModelSpace modelSpace(SkinnedModel const &model, Pose const &pose)
{
    ModelSpace result{{}, std::vector<glm::quat>(pose.size(), glm::quat(1.0f, 0.0f, 0.0f, 0.0f))};
    computeNodeTransforms(model, pose, result.matrices);
    for (int const node : model.order)
    {
        auto const idx = static_cast<size_t>(node);
        int const parent = model.parents[idx];
        if (parent < 0)
        {
            result.rotations[idx] = pose[idx].rotation;
            continue;
        }
        auto const parentIdx = static_cast<size_t>(parent);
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

// The spine chain only shares its source rotation out when the bend is large: everyday motion
// keeps the single-hinge result, so only extreme poses change.
constexpr float kSpineShareStart = glm::radians(55.0f);
constexpr float kSpineShareEnd = glm::radians(85.0f);

} // namespace

std::expected<Retarget, std::string>
Retarget::create(SkinnedModel const &source, SkinnedModel const &target)
{
    for (Chain const &chain : kChains)
        for (char const *bone : {chain.bone, chain.child})
            if (not chain.optional and bone and not humanBone(target, bone))
                return std::unexpected(std::format("the model has no '{}' bone", bone));
    if (not humanBone(source, "hips"))
        return std::unexpected("the source model has no 'hips' bone");
    // Present in both now (checked above).
    auto const targetNode = [&](char const *name) { return target.humanBones.at(name); };

    Retarget retarget;
    ModelSpace const sourceRest = modelSpace(source, source.restPose);
    ModelSpace const targetRest = modelSpace(target, target.restPose);
    retarget.d_sourceRest = sourceRest.rotations;
    // A T-pose and an arms-down rest pose hold the collarbones differently, so their motion from
    // the rest pose doesn't carry over. Measure it from the source's idle: a standing character
    // keeps its own shoulders, and walking adds the shoulder swing.
    if (int const idle = source.findClip("Idle"); idle >= 0)
    {
        Pose idlePose = source.restPose;
        sampleClip(source.clips[static_cast<size_t>(idle)], 0.0f, idlePose);
        ModelSpace const sourceIdle = modelSpace(source, idlePose);
        for (char const *bone : {"leftShoulder", "rightShoulder"})
            if (std::optional<int> const node = humanBone(source, bone))
                retarget.d_sourceRest[static_cast<size_t>(*node)] =
                    sourceIdle.rotations[static_cast<size_t>(*node)];
    }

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
        std::optional<int> const child =
            chain.child ? humanBone(target, chain.child) : std::nullopt;
        if (not child)
            return std::nullopt;
        glm::vec3 const offset =
            position(targetRest, *child) - position(targetRest, targetNode(chain.bone));
        return retarget.d_facing * glm::normalize(offset);
    };

    retarget.d_linkOfTarget.assign(target.restPose.size(), -1);
    std::optional<glm::vec3> previousSourceDirection;
    std::optional<glm::vec3> previousTargetDirection;
    glm::quat spineAlign(1.0f, 0.0f, 0.0f, 0.0f); // aligns the target's spine chain with the source
    for (Chain const &chain : kChains)
    {
        std::optional<int> const sourceBone = humanBone(source, chain.bone);
        std::optional<int> const targetBone = humanBone(target, chain.bone);
        if (not sourceBone or not targetBone)
            continue; // e.g. the mannequin has no feet: they follow the shins

        // A source bone without a child (the mannequin's forearm) continues its parent's line.
        std::optional<glm::vec3> fromDirection = sourceDirection(chain);
        if (not fromDirection and chain.child)
            fromDirection = previousSourceDirection;
        previousSourceDirection = fromDirection;
        std::optional<glm::vec3> toDirection = targetDirection(chain);
        if (not toDirection and chain.child)
            toDirection = previousTargetDirection;
        previousTargetDirection = toDirection;

        glm::quat align(1.0f, 0.0f, 0.0f, 0.0f); // maps the source direction onto the target's
        if (fromDirection and toDirection)
            align = rotationBetween(*fromDirection, *toDirection);
        if (std::string_view(chain.bone) == "spine")
            spineAlign = align;
        glm::quat const targetRestRotation =
            retarget.d_facing * targetRest.rotations[static_cast<size_t>(*targetBone)];
        retarget.d_linkOfTarget[static_cast<size_t>(*targetBone)] =
            static_cast<int>(retarget.d_links.size());
        retarget.d_links.push_back(
            {*sourceBone, *targetBone, glm::normalize(glm::inverse(align) * targetRestRotation)});
    }

    // A character with a full spine chain bends it smoothly: share the source's single spine
    // rotation down the chain, so clothes weighted across it curve instead of shearing at one
    // hinge. The mannequin target has only one spine bone, so its baking is unchanged.
    std::optional<int> const targetSpine = humanBone(target, "spine");
    std::optional<int> const targetChest = humanBone(target, "chest");
    std::optional<int> const targetUpperChest = humanBone(target, "upperChest");
    std::optional<int> const sourceSpine = humanBone(source, "spine");
    if (targetSpine and targetChest and sourceSpine)
    {
        auto const share = [&](int node, float weight)
        {
            retarget.d_linkOfTarget[static_cast<size_t>(node)] =
                static_cast<int>(retarget.d_links.size());
            glm::quat const targetRestRotation = glm::inverse(spineAlign) * retarget.d_facing *
                targetRest.rotations[static_cast<size_t>(node)];
            retarget.d_links.push_back({*sourceSpine, node, targetRestRotation, weight});
        };
        int const spineLink = retarget.d_linkOfTarget[static_cast<size_t>(*targetSpine)];
        if (spineLink >= 0)
            retarget.d_links[static_cast<size_t>(spineLink)].weight =
                targetUpperChest ? 0.75f : 0.8f;
        share(*targetChest, targetUpperChest ? 0.9f : 1.0f);
        if (targetUpperChest)
            share(*targetUpperChest, 1.0f);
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
    // The source's hips move in their parent's frame, which need not be model space: a Z-up
    // armature's root turns the hips' bob into what would otherwise read as a step forward.
    int const sourceHipsParent = source.parents[static_cast<size_t>(retarget.d_sourceHips)];
    glm::mat3 const sourceParentRest = sourceHipsParent < 0
        ? glm::mat3(1.0f)
        : glm::mat3(sourceRest.matrices[static_cast<size_t>(sourceHipsParent)]);
    retarget.d_toHipsParent = glm::inverse(parentRest) *
        glm::mat3_cast(glm::inverse(retarget.d_facing)) * sourceParentRest;
    retarget.d_eyes = {
        humanBone(target, "leftEye").value_or(-1), humanBone(target, "rightEye").value_or(-1)};
    // The shared rig has no finger tracks. Give straight bind-pose fingers a loose curl
    // around the palm's transverse axis, leaving an already curled hand alone.
    for (std::string const side : {"left", "right"})
    {
        std::string const indexName = side + "IndexProximal";
        std::string const littleName = side + "LittleProximal";
        if (source.humanBones.contains(indexName) or not target.humanBones.contains(indexName) or
            not target.humanBones.contains(littleName))
            continue;
        glm::vec3 across = position(targetRest, target.humanBones.at(indexName)) -
            position(targetRest, target.humanBones.at(littleName));
        if (glm::length(across) < 1e-5f)
            continue;
        across = glm::normalize(across) * (side == "left" ? -1.0f : 1.0f);
        glm::vec3 const wrist = position(targetRest, target.humanBones.at(side + "Hand"));
        float curl = 0.18f;
        for (char const *digit : {"Index", "Middle", "Ring", "Little"})
        {
            std::string const name = side + digit;
            glm::vec3 previous = wrist;
            for (auto const &[joint, child] :
                 {std::pair{"Proximal", "Intermediate"}, std::pair{"Intermediate", "Distal"}})
            {
                if (not target.humanBones.contains(name + joint) or
                    not target.humanBones.contains(name + child))
                    break;
                int const node = target.humanBones.at(name + joint);
                glm::vec3 const knuckle = position(targetRest, node);
                glm::vec3 const before = knuckle - previous;
                glm::vec3 const after =
                    position(targetRest, target.humanBones.at(name + child)) - knuckle;
                previous = knuckle;
                if (glm::length(before) < 1e-5f or glm::length(after) < 1e-5f)
                    continue;
                float const bend = std::atan2(
                    glm::dot(across, glm::cross(before, after)), glm::dot(before, after));
                auto const idx = static_cast<size_t>(node);
                glm::vec3 const axis = glm::inverse(targetRest.rotations[idx]) * across;
                retarget.d_fingers.push_back(
                    {idx,
                     target.restPose[idx].rotation *
                         glm::angleAxis(std::clamp(curl - bend, 0.0f, curl), axis)});
            }
            curl += 0.045f;
        }
    }
    retarget.configureClearance(target);
    retarget.configureArmHang(source, target);
    return retarget;
}

void Retarget::configureArmHang(SkinnedModel const &source, SkinnedModel const &target)
{
    int const idle = source.findClip("Idle");
    if (idle < 0 or target.mesh.skinnedVertices.empty())
        return;
    Pose sourceIdle = source.restPose;
    sampleClip(source.clips[static_cast<size_t>(idle)], 0.0f, sourceIdle);
    ModelSpace const sourceSpace = modelSpace(source, sourceIdle);
    ModelSpace const targetRest = modelSpace(target, target.restPose);
    std::vector<glm::mat4> palette;
    computePalette(target, target.restPose, palette);

    // Body vertices: not the arms themselves, and not the head with its hair.
    std::vector<bool> excluded(target.restPose.size(), false);
    for (char const *bone : {"leftUpperArm", "rightUpperArm", "head"})
        if (std::optional<int> const node = humanBone(target, bone))
        {
            excluded[static_cast<size_t>(*node)] = true;
            for (int const child : target.order) // parents come first
            {
                int const parent = target.parents[static_cast<size_t>(child)];
                if (parent >= 0 and excluded[static_cast<size_t>(parent)])
                    excluded[static_cast<size_t>(child)] = true;
            }
        }
    std::vector<glm::vec3> body;
    for (gfx::SkinnedVertex const &vertex : target.mesh.skinnedVertices)
    {
        float skipped = 0.0f;
        glm::vec4 point(0.0f);
        for (glm::length_t idx = 0; idx < 4; ++idx)
        {
            uint32_t const joint = vertex.joints[idx];
            if (excluded[static_cast<size_t>(target.palette[joint].node)])
                skipped += vertex.weights[idx];
            point += palette[joint] * vertex.position * vertex.weights[idx];
        }
        if (skipped < 0.3f)
            body.push_back(d_facing * glm::vec3(point)); // source space: +x is the left side
    }

    for (size_t side = 0; side < 2; ++side)
    {
        std::string const prefix = side == 0 ? "left" : "right";
        std::optional<int> const sourceUpper = humanBone(source, (prefix + "UpperArm").c_str());
        std::optional<int> const sourceLower = humanBone(source, (prefix + "LowerArm").c_str());
        std::optional<int> const targetUpper = humanBone(target, (prefix + "UpperArm").c_str());
        std::optional<int> const targetLower = humanBone(target, (prefix + "LowerArm").c_str());
        std::optional<int> const targetHand = humanBone(target, (prefix + "Hand").c_str());
        if (not sourceUpper or not sourceLower or not targetUpper or not targetLower or
            not targetHand)
            continue;
        ArmHang &arm = d_hang[side];
        arm.target = *targetUpper;
        arm.sourceUpper = *sourceUpper;
        arm.sourceLower = *sourceLower;
        arm.sourceParent = source.parents[static_cast<size_t>(*sourceUpper)];
        arm.side = side == 0 ? 1.0f : -1.0f;

        // The source's relaxed arm: its sideways angle from hanging straight down.
        glm::vec3 const sourceArm =
            position(sourceSpace, *sourceLower) - position(sourceSpace, *sourceUpper);
        float const sourceHang = std::atan2(sourceArm.x * arm.side, -sourceArm.y);
        // A relaxed upper arm hangs about straight down; some motion sets keep it pulled back.
        float const sourcePitch = std::atan2(sourceArm.z, -sourceArm.y);
        arm.forward = std::clamp(0.03f - sourcePitch, 0.0f, 0.35f);

        // The smallest angle at which the target's arm, hanging from its shoulder, passes
        // outside its torso, hips and clothes, with the arm's own thickness.
        glm::vec3 const shoulder = d_facing * position(targetRest, *targetUpper);
        float const length =
            glm::length(position(targetRest, *targetLower) - position(targetRest, *targetUpper)) +
            glm::length(position(targetRest, *targetHand) - position(targetRest, *targetLower));
        float const thickness = 0.07f * length;
        float targetHang = 0.0f;
        for (glm::vec3 const &point : body)
        {
            float const drop = shoulder.y - point.y;
            if (drop < 0.35f * length or drop > length or
                std::abs(point.z - shoulder.z) > 0.25f * length)
                continue;
            float const outward = (point.x - shoulder.x) * arm.side;
            targetHang = std::max(targetHang, std::atan2(outward + thickness, drop));
        }
        arm.correction = std::clamp(targetHang - sourceHang, -0.35f, 0.35f);
    }
}

void Retarget::configureClearance(SkinnedModel const &target)
{
    if (target.vrm.outfitContactNodes.empty())
        return;
    std::vector<bool> contactNodes(target.restPose.size(), false);
    for (int const node : target.vrm.outfitContactNodes)
        contactNodes[static_cast<size_t>(node)] = true;
    std::vector<glm::mat4> rest;
    std::vector<glm::mat4> palette;
    computeNodeTransforms(target, target.restPose, rest);
    computePalette(target, target.restPose, palette);
    glm::vec3 low(std::numeric_limits<float>::max());
    glm::vec3 high(-std::numeric_limits<float>::max());
    struct Candidate
    {
        glm::vec3                 position;
        gfx::SkinnedVertex const *vertex;
    };
    std::vector<Candidate> candidates;
    for (gfx::SkinnedVertex const &vertex : target.mesh.skinnedVertices)
    {
        float weight = 0.0f;
        glm::vec4 position(0.0f);
        for (glm::length_t idx = 0; idx < vertex.joints.length(); ++idx)
        {
            uint32_t const joint = vertex.joints[idx];
            weight += contactNodes[static_cast<size_t>(target.palette[joint].node)]
                ? vertex.weights[idx]
                : 0.0f;
            position += palette[joint] * vertex.position * vertex.weights[idx];
        }
        if (weight < 0.35f)
            continue;
        candidates.push_back({glm::vec3(position), &vertex});
        low = glm::min(low, glm::vec3(position));
        high = glm::max(high, glm::vec3(position));
    }
    if (low.x >= high.x or low.y >= high.y or low.z >= high.z)
        return;

    d_outfitCenter = (low + high) * 0.5f;
    // Keep the outside vertex on each side in height/depth bins, including its skin weights.
    constexpr size_t kBins = 16;
    std::array<Candidate const *, 2 * kBins * kBins> surface{};
    for (Candidate const &candidate : candidates)
    {
        glm::vec3 const uv = (candidate.position - low) / (high - low);
        size_t const row = std::min(static_cast<size_t>(uv.y * kBins), kBins - 1);
        size_t const column = std::min(static_cast<size_t>(uv.z * kBins), kBins - 1);
        size_t const side = candidate.position.x >= d_outfitCenter.x ? 1 : 0;
        Candidate const *&outer = surface[(side * kBins + row) * kBins + column];
        if (not outer or
            std::abs(candidate.position.x - d_outfitCenter.x) >
                std::abs(outer->position.x - d_outfitCenter.x))
            outer = &candidate;
    }
    for (Candidate const *sample : surface)
        if (sample)
            d_outfitSamples.push_back(
                {sample->vertex->position, sample->vertex->joints, sample->vertex->weights});
    d_clearanceMargin = 0.025f / std::max(glm::length(glm::vec3(target.rootFix[0])), 1e-5f);
    d_inverseHipsRest = glm::inverse(rest[static_cast<size_t>(d_targetHips)]);
    d_arms = {{
        {target.humanBones.at("leftUpperArm"),
         target.humanBones.at("leftLowerArm"),
         target.humanBones.at("leftHand")},
        {target.humanBones.at("rightUpperArm"),
         target.humanBones.at("rightLowerArm"),
         target.humanBones.at("rightHand")},
    }};
}

void Retarget::clearOutfit(Pose &pose, SkinnedModel const &target, float weight) const
{
    if (weight <= 0.0f or d_outfitSamples.empty())
        return;
    ModelSpace const space = modelSpace(target, pose);
    glm::mat4 const fromOutfit =
        space.matrices[static_cast<size_t>(d_targetHips)] * d_inverseHipsRest;
    glm::mat4 const toOutfit = glm::inverse(fromOutfit);
    std::vector<glm::vec3> surface;
    surface.reserve(d_outfitSamples.size());
    for (SurfaceSample const &sample : d_outfitSamples)
    {
        glm::vec4 point(0.0f);
        for (glm::length_t idx = 0; idx < 4; ++idx)
        {
            if (sample.weights[idx] <= 0.0f)
                continue;
            PaletteEntry const &joint = target.palette[sample.joints[idx]];
            point += space.matrices[static_cast<size_t>(joint.node)] *
                (joint.inverseBind * sample.position) * sample.weights[idx];
        }
        surface.emplace_back(toOutfit * point);
    }
    for (Arm const &arm : d_arms)
    {
        glm::vec3 const shoulder = position(space, arm.upper);
        glm::vec3 const elbow = position(space, arm.lower);
        glm::vec3 const wrist = position(space, arm.hand);
        float const upper = glm::length(elbow - shoulder);
        float const lower = glm::length(wrist - elbow);
        if (std::min(upper, lower) < 1e-5f)
            continue;

        glm::vec3 const localShoulder(toOutfit * glm::vec4(shoulder, 1.0f));
        float const side = localShoulder.x >= d_outfitCenter.x ? 1.0f : -1.0f;
        float push = 0.0f;
        // Check the forearm, wrist and palm against the animated garment surface in the hips'
        // frame.
        for (float const along : {0.55f, 0.8f, 1.0f, 1.22f})
        {
            glm::vec3 const point = elbow + (wrist - elbow) * along;
            glm::vec3 const local(toOutfit * glm::vec4(point, 1.0f));
            for (glm::vec3 const &sample : surface)
            {
                glm::vec2 const delta(local.y - sample.y, local.z - sample.z);
                float const radius = d_clearanceMargin * 1.5f;
                float const remaining = radius * radius - glm::dot(delta, delta);
                if (remaining > 0.0f)
                    push = std::max(
                        push, ((sample.x - local.x) * side + std::sqrt(remaining)) / along);
            }
        }
        if (push <= 0.0f)
            continue;
        glm::vec3 const offset =
            glm::vec3(fromOutfit[0]) * (side * std::min(push, (upper + lower) * 0.45f) * weight);
        glm::vec3 const reach = wrist + offset - shoulder;
        float const distance = glm::length(reach);
        if (distance < 1e-5f)
            continue;

        glm::vec3 const direction = reach / distance;
        float const length = std::clamp(
            distance,
            std::abs(upper - lower) + 1e-5f,
            std::max(glm::length(wrist - shoulder), std::abs(upper - lower) + 1e-5f));
        glm::vec3 bend = elbow - shoulder - direction * glm::dot(elbow - shoulder, direction);
        if (glm::dot(bend, bend) < 1e-8f)
            bend = glm::cross(direction, glm::vec3(fromOutfit[0]) * side);
        if (glm::dot(bend, bend) < 1e-8f)
            continue;
        // Solve the triangle analytically, keeping the elbow in its animated bend plane.
        float const along = (upper * upper - lower * lower + length * length) / (2.0f * length);
        float const height = std::sqrt(std::max(0.0f, upper * upper - along * along));
        glm::vec3 const newElbow = shoulder + direction * along + glm::normalize(bend) * height;
        glm::vec3 const newWrist = shoulder + direction * length;
        glm::quat const upperChange =
            rotationBetween((elbow - shoulder) / upper, glm::normalize(newElbow - shoulder));
        glm::quat const lowerChange = rotationBetween(
            upperChange * ((wrist - elbow) / lower), glm::normalize(newWrist - newElbow));

        auto const upperIdx = static_cast<size_t>(arm.upper);
        auto const lowerIdx = static_cast<size_t>(arm.lower);
        glm::quat const upperParent =
            space.rotations[upperIdx] * glm::inverse(pose[upperIdx].rotation);
        glm::quat const lowerParent =
            space.rotations[lowerIdx] * glm::inverse(pose[lowerIdx].rotation);
        pose[upperIdx].rotation =
            glm::normalize(glm::inverse(upperParent) * upperChange * space.rotations[upperIdx]);
        pose[lowerIdx].rotation = glm::normalize(
            glm::inverse(upperChange * lowerParent) * lowerChange * upperChange *
            space.rotations[lowerIdx]);
    }
}

Pose Retarget::apply(
    SkinnedModel const &source,
    SkinnedModel const &target,
    Pose const &sourcePose,
    float outfitClearance,
    float gazeYaw) const
{
    ModelSpace const sourceNow = modelSpace(source, sourcePose);

    Pose pose = target.restPose;
    for (FingerRest const &finger : d_fingers)
        pose[finger.node].rotation = finger.rotation;
    std::vector<glm::quat> rotations(pose.size(), glm::quat(1.0f, 0.0f, 0.0f, 0.0f));
    glm::quat const gaze = glm::angleAxis(gazeYaw, glm::vec3(0, 1, 0));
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
            if (node == d_eyes[0] or node == d_eyes[1])
                rotations[idx] = gaze * rotations[idx];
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
        glm::quat const share = [&]
        {
            float weight = l.weight;
            if (weight < 0.999f)
            {
                float const blend =
                    glm::smoothstep(kSpineShareStart, kSpineShareEnd, glm::angle(change));
                weight = glm::mix(1.0f, weight, blend);
            }
            return weight >= 0.999f ? change
                                    : glm::slerp(glm::quat(1.0f, 0.0f, 0.0f, 0.0f), change, weight);
        }();
        rotations[idx] = glm::normalize(share * l.restOffset);
        for (ArmHang const &arm : d_hang)
        {
            if (node != arm.target)
                continue;
            // Turn about the torso's forward axis. Raised arms are already clear of the body.
            glm::quat const torso = arm.sourceParent < 0
                ? glm::quat(1.0f, 0.0f, 0.0f, 0.0f)
                : sourceNow.rotations[static_cast<size_t>(arm.sourceParent)] *
                    glm::inverse(d_sourceRest[static_cast<size_t>(arm.sourceParent)]);
            glm::vec3 const direction =
                position(sourceNow, arm.sourceLower) - position(sourceNow, arm.sourceUpper);
            glm::vec3 const down = torso * glm::vec3(0.0f, -1.0f, 0.0f);
            glm::vec3 const outward = torso * glm::vec3(arm.side, 0.0f, 0.0f);
            float const raised =
                std::atan2(glm::dot(direction, outward), glm::dot(direction, down));
            float const weight = 1.0f - glm::smoothstep(0.6f, 1.2f, raised);
            glm::vec3 const forward = torso * glm::vec3(0.0f, 0.0f, 1.0f);
            glm::vec3 const sideways = torso * glm::vec3(1.0f, 0.0f, 0.0f);
            // The forward turn holds at every angle: it only moves the whole swing forward.
            rotations[idx] = glm::normalize(
                glm::angleAxis(arm.correction * weight * arm.side, forward) *
                glm::angleAxis(-arm.forward, sideways) * rotations[idx]);
        }
        pose[idx].rotation = parent < 0
            ? rotations[idx]
            : glm::normalize(glm::inverse(parentRotation) * rotations[idx]);
    }

    // A large head-versus-chest bend is shared with the neck instead of hinging entirely at the
    // head, so the neck mesh curves over two joints. Ordinary head motion is below the gate.
    int const neck = humanBone(target, "neck").value_or(-1);
    int const head = humanBone(target, "head").value_or(-1);
    if (neck >= 0 and head >= 0 and target.parents[static_cast<size_t>(head)] == neck)
    {
        int const parent = target.parents[static_cast<size_t>(neck)];
        if (parent >= 0)
        {
            auto const upperIdx = static_cast<size_t>(parent);
            auto const neckIdx = static_cast<size_t>(neck);
            auto const headIdx = static_cast<size_t>(head);
            glm::quat const upperRotation = rotations[upperIdx];
            glm::quat const headRotation = rotations[headIdx];
            float const bend = glm::angle(glm::inverse(upperRotation) * headRotation);
            float const blend = glm::smoothstep(glm::radians(45.0f), glm::radians(90.0f), bend);
            if (blend > 0.0f)
            {
                glm::quat const neckRotation =
                    glm::slerp(upperRotation, headRotation, 0.5f * blend);
                pose[neckIdx].rotation = glm::normalize(glm::inverse(upperRotation) * neckRotation);
                pose[headIdx].rotation = glm::normalize(glm::inverse(neckRotation) * headRotation);
                rotations[neckIdx] = neckRotation;
            }
        }
    }

    // Hips offset from the rest position, in the source hips' parent frame.
    auto const sourceHips = static_cast<size_t>(d_sourceHips);
    glm::vec3 const offset =
        sourcePose[sourceHips].translation - source.restPose[sourceHips].translation;
    auto const targetHips = static_cast<size_t>(d_targetHips);
    pose[targetHips].translation += d_toHipsParent * (offset * d_hipsScale);
    if (outfitClearance > 0.0f and d_clearanceMargin > 0.0f)
        clearOutfit(pose, target, outfitClearance);
    return pose;
}

} // namespace grphx
