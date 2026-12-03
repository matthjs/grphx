#include "anim/body_colliders.hpp"

#include "anim/animation.hpp"
#include "core/log.hpp"

#include <glm/gtc/constants.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <optional>
#include <string_view>

namespace grphx
{

glm::vec3 closestPoint(Capsule const &capsule, glm::vec3 point)
{
    glm::vec3 const axis = capsule.end - capsule.start;
    float const squared = glm::dot(axis, axis);
    if (squared <= 1e-10f)
        return capsule.start;
    return capsule.start +
        axis * std::clamp(glm::dot(point - capsule.start, axis) / squared, 0.0f, 1.0f);
}

float maxScale(glm::mat4 const &matrix)
{
    return std::max(
        {glm::length(glm::vec3(matrix[0])),
         glm::length(glm::vec3(matrix[1])),
         glm::length(glm::vec3(matrix[2]))});
}

float surfaceRadius(
    std::vector<glm::vec3> const &cloud, Capsule const &axis, Surface surface, float coverage)
{
    constexpr int kAlong = 8;
    constexpr int kAround = 16;
    bool const inner = surface == Surface::Innermost;
    float const empty = inner ? std::numeric_limits<float>::max() : -1.0f;
    glm::vec3 const direction = axis.end - axis.start;
    float const length2 = glm::dot(direction, direction);
    glm::vec3 const up = length2 > 1e-10f ? direction / std::sqrt(length2) : glm::vec3(0, 1, 0);
    glm::vec3 const side = glm::normalize(
        glm::cross(up, std::abs(up.x) < 0.9f ? glm::vec3(1, 0, 0) : glm::vec3(0, 0, 1)));
    glm::vec3 const front = glm::cross(up, side);
    std::vector<float> bins(static_cast<size_t>(kAlong * kAround), empty);
    for (glm::vec3 const &point : cloud)
    {
        glm::vec3 const offset = point - closestPoint(axis, point);
        float const along =
            length2 > 1e-10f ? glm::dot(point - axis.start, direction) / length2 : 0.5f;
        float const angle = std::atan2(glm::dot(offset, front), glm::dot(offset, side));
        int const row = std::clamp(static_cast<int>(along * kAlong), 0, kAlong - 1);
        int const column = std::clamp(
            static_cast<int>((angle / (2.0f * glm::pi<float>()) + 0.5f) * kAround), 0, kAround - 1);
        float &bin = bins[static_cast<size_t>(row) * kAround + static_cast<size_t>(column)];
        float const distance = glm::length(offset);
        bin = inner ? std::min(bin, distance) : std::max(bin, distance);
    }
    std::erase(bins, empty);
    if (bins.empty())
        return 0.0f;
    auto const cut =
        bins.begin() + static_cast<std::ptrdiff_t>(coverage * static_cast<float>(bins.size() - 1));
    std::ranges::nth_element(bins, cut);
    return *cut;
}

namespace
{

// A capsule from one humanoid bone to the next.
struct BoneSpan
{
        std::string_view from;
        std::string_view to;
};

std::optional<int> humanBone(SkinnedModel const &model, std::string_view name)
{
    auto const found = model.humanBones.find(std::string(name));
    if (found == model.humanBones.end())
        return std::nullopt;
    return found->second;
}

} // namespace

void fitHairColliders(SkinnedModel &model)
{
    std::vector<bool> excluded(model.parents.size(), false); // hair
    bool anyHair = false;
    for (SpringChain const &chain : model.vrm.springs)
        if (chain.hair)
            for (SpringJoint const &joint : chain.joints)
            {
                excluded[static_cast<size_t>(joint.node)] = true;
                anyHair = true;
            }
    if (not anyHair)
        return;

    bool const upperChest = humanBone(model, "upperChest").has_value();
    std::vector<BoneSpan> spans{
        {"spine", "chest"},
        {"chest", upperChest ? "upperChest" : "neck"},
        {"leftUpperArm", "leftLowerArm"},
        {"rightUpperArm", "rightLowerArm"},
        {"leftLowerArm", "leftHand"},
        {"rightLowerArm", "rightHand"},
    };
    if (upperChest)
        spans.push_back({"upperChest", "neck"});
    if (humanBone(model, "leftShoulder") and humanBone(model, "rightShoulder"))
    {
        spans.push_back({"leftShoulder", "leftUpperArm"});
        spans.push_back({"rightShoulder", "rightUpperArm"});
    }
    std::erase_if(
        spans,
        [&](BoneSpan const &span)
        { return not humanBone(model, span.from) or not humanBone(model, span.to); });

    // Each body vertex belongs to the span of the nearest listed bone above it. The neck and the
    // hands end the spans: the head and hands are not part of them.
    std::vector<int> segment(model.parents.size(), -1);
    std::vector<bool> stop(model.parents.size(), false);
    for (std::string_view const name : {"neck", "leftHand", "rightHand"})
        if (std::optional<int> const node = humanBone(model, name))
            stop[static_cast<size_t>(*node)] = true;
    for (int const node : model.order)
    {
        auto const idx = static_cast<size_t>(node);
        int const parent = model.parents[idx];
        auto const listed = std::ranges::find_if(
            spans, [&](BoneSpan const &span) { return *humanBone(model, span.from) == node; });
        if (listed != spans.end())
            segment[idx] = static_cast<int>(listed - spans.begin());
        else if (parent >= 0 and not stop[idx] and not excluded[idx])
            segment[idx] = segment[static_cast<size_t>(parent)];
    }

    std::vector<glm::mat4> rest;
    std::vector<glm::mat4> palette;
    computeNodeTransforms(model, model.restPose, rest);
    computePalette(model, model.restPose, palette);
    std::vector<std::vector<glm::vec3>> points(spans.size());
    for (gfx::SkinnedVertex const &vertex : model.mesh.skinnedVertices)
    {
        glm::length_t strongest = 0;
        for (glm::length_t slot = 1; slot < 4; ++slot)
            if (vertex.weights[slot] > vertex.weights[strongest])
                strongest = slot;
        int const owner =
            segment[static_cast<size_t>(model.palette[vertex.joints[strongest]].node)];
        if (owner < 0)
            continue;
        glm::mat4 skin(0.0f);
        for (glm::length_t slot = 0; slot < 4; ++slot)
            skin += palette[vertex.joints[slot]] * vertex.weights[slot];
        points[static_cast<size_t>(owner)].emplace_back(skin * vertex.position);
    }

    // The hair in its rest pose: each joint and its tail, with the joint's radius.
    std::vector<glm::vec4> hair;
    for (SpringChain const &chain : model.vrm.springs)
        if (chain.hair)
            for (SpringJoint const &joint : chain.joints)
            {
                glm::mat4 const &matrix = rest[static_cast<size_t>(joint.node)];
                float const radius = joint.radius * maxScale(matrix);
                hair.emplace_back(glm::vec3(matrix[3]), radius);
                hair.emplace_back(glm::vec3(matrix * glm::vec4(joint.tail, 1.0f)), radius);
            }

    constexpr float kCoverage = 0.9f;    // of the outer surface's directions
    constexpr float kArmCoverage = 0.5f; // of the arm's directions: a round limb
    constexpr float kSmallest = 0.01f;   // metres: a capsule the hair barely clears adds nothing
    std::vector<size_t> added;
    for (size_t span = 0; span < spans.size(); ++span)
    {
        if (points[span].size() < 8)
            continue;
        // NOLINTNEXTLINE(bugprone-unchecked-optional-access): filtered to present bones
        int const node = humanBone(model, spans[span].from).value();
        // NOLINTNEXTLINE(bugprone-unchecked-optional-access): filtered to present bones
        int const endNode = humanBone(model, spans[span].to).value();
        Capsule const axis{
            glm::vec3(rest[static_cast<size_t>(node)][3]),
            glm::vec3(rest[static_cast<size_t>(endNode)][3]),
            0.0f};
        // The torso is fitted over the clothes, which the hair rests on. Arms swing into the
        // hair, and their rest pose (raised) says nothing about how close it hangs: fitted over
        // a full sleeve they would fan the hair out, so they follow the arm itself.
        bool const arm = spans[span].from.find("Arm") != std::string_view::npos;
        float radius = arm ? surfaceRadius(points[span], axis, Surface::Innermost, kArmCoverage)
                           : surfaceRadius(points[span], axis, Surface::Outermost, kCoverage);
        // As large as the body, but never into the hair as it was authored to hang: on the back
        // that is the surface the hair rests on.
        for (glm::vec4 const &joint : hair)
        {
            glm::vec3 const position(joint);
            radius =
                std::min(radius, glm::length(position - closestPoint(axis, position)) - joint.w);
        }
        if (radius < kSmallest)
            continue;
        glm::mat4 const toNode = glm::inverse(rest[static_cast<size_t>(node)]);
        added.push_back(model.vrm.colliders.size());
        model.vrm.colliders.push_back(
            {node,
             glm::vec3(toNode * glm::vec4(axis.start, 1.0f)),
             glm::vec3(toNode * glm::vec4(axis.end, 1.0f)),
             radius});
    }
    for (SpringChain &chain : model.vrm.springs)
        if (chain.hair)
            chain.colliders.insert(chain.colliders.end(), added.begin(), added.end());
    log::info("  Hair: {} body colliders", added.size());
}

} // namespace grphx
