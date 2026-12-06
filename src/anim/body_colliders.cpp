#include "anim/body_colliders.hpp"

#include "anim/animation.hpp"
#include "core/log.hpp"

#include <glm/gtc/constants.hpp>

#include <algorithm>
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

float distanceToSegment(glm::vec3 point, glm::vec3 from, glm::vec3 to)
{
    return glm::distance(point, closestPoint(Capsule{from, to, 0.0f}, point));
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

    struct Span
    {
        int   start;
        int   end;
        float coverage;
    };
    constexpr float kTorsoCoverage = 0.9f;
    constexpr float kArmCoverage = 0.5f;
    constexpr int kOutsideSpans = -2;
    std::vector<Span> spans;
    std::vector<int> segment(model.parents.size(), -1);
    for (size_t idx = 0; idx < segment.size(); ++idx)
        if (excluded[idx])
            segment[idx] = kOutsideSpans;
    for (std::string_view const name : {"neck", "leftHand", "rightHand"})
        if (std::optional<int> const node = model.humanBone(name))
            segment[static_cast<size_t>(*node)] = kOutsideSpans;

    auto const add = [&](std::string_view from, std::string_view to, float coverage)
    {
        std::optional<int> const start = model.humanBone(from);
        std::optional<int> const end = model.humanBone(to);
        if (not start or not end)
            return;
        if (segment[static_cast<size_t>(*start)] < 0)
            segment[static_cast<size_t>(*start)] = static_cast<int>(spans.size());
        spans.push_back({*start, *end, coverage});
    };
    bool const upperChest = model.humanBone("upperChest").has_value();
    add("spine", "chest", kTorsoCoverage);
    add("chest", upperChest ? "upperChest" : "neck", kTorsoCoverage);
    add("leftUpperArm", "leftLowerArm", kArmCoverage);
    add("rightUpperArm", "rightLowerArm", kArmCoverage);
    add("leftLowerArm", "leftHand", kArmCoverage);
    add("rightLowerArm", "rightHand", kArmCoverage);
    if (upperChest)
        add("upperChest", "neck", kTorsoCoverage);
    if (model.humanBone("leftShoulder") and model.humanBone("rightShoulder"))
    {
        add("leftShoulder", "leftUpperArm", kTorsoCoverage);
        add("rightShoulder", "rightUpperArm", kTorsoCoverage);
    }
    inheritNodeLabels(segment, model);

    std::vector<glm::mat4> rest;
    std::vector<glm::mat4> palette;
    computeNodeTransforms(model, model.restPose, rest);
    paletteFromNodes(palette, model, rest);
    std::vector<std::vector<glm::vec3>> points(spans.size());
    for (gfx::SkinnedVertex const &vertex : model.mesh.skinnedVertices)
    {
        int const owner = segment[static_cast<size_t>(mainBone(model, vertex))];
        if (owner < 0)
            continue;
        glm::mat4 const skin = blendedMatrix(palette, vertex.joints, vertex.weights);
        points[static_cast<size_t>(owner)].emplace_back(skin * vertex.position);
    }

    constexpr float kSmallest = 0.01f; // metres: a thinner capsule adds nothing
    std::vector<size_t> added;
    for (size_t span = 0; span < spans.size(); ++span)
    {
        if (points[span].size() < 8)
            continue;
        auto const [node, endNode, coverage] = spans[span];
        Capsule const axis{
            glm::vec3(rest[static_cast<size_t>(node)][3]),
            glm::vec3(rest[static_cast<size_t>(endNode)][3]),
            0.0f};
        // Hair rests on the clothed silhouette and can keep overlaps authored at rest.
        float const radius = surfaceRadius(points[span], axis, Surface::Outermost, coverage);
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
