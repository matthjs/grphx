#include "anim/limb_ik.hpp"

#include "anim/skin_surface.hpp"
#include "anim/vrm.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <utility>

namespace grphx
{

namespace
{

constexpr size_t kPointsPerBone = 400; // enough of a bone's surface to find its lowest point
constexpr float kFreeShare = 0.05f;    // vertices moved more by hair or garment springs hang free
constexpr float kRestTolerance = 0.0005f; // metres: already resting within half a millimetre
constexpr int kRestPasses = 6;            // the lowest point moves a little as a segment turns
constexpr float kNearJoint = 0.3f;        // the share of a segment next to a joint that rests there
constexpr float kTight = 0.025f;          // metres: clothing this close to the skin touches with it
constexpr float kBeyond = 0.5f; // how far the skin around a joint reaches past it, along the bone

bool isFingerOrToe(std::string_view name)
{
    return std::ranges::any_of(
        std::array<std::string_view, 6>{"Thumb", "Index", "Middle", "Ring", "Little", "Toes"},
        [&](std::string_view part) { return name.contains(part); });
}

// `direction` turned up or down about the horizontal, keeping its heading and length, so that it
// rises by `rise`.
glm::vec3 toHeight(glm::vec3 direction, float rise)
{
    float const length = glm::length(direction);
    glm::vec2 const horizontal(direction.x, direction.z);
    if (length < 1e-5f or glm::length(horizontal) < 1e-5f)
        return direction;
    float const y = std::clamp(rise, -0.999f * length, 0.999f * length);
    glm::vec2 const flat = glm::normalize(horizontal) * std::sqrt(length * length - y * y);
    return {flat.x, y, flat.y};
}

// Turns the bone at `node` about its joint so that the point `end` (metres) rises by `rise`.
void raise(
    Pose &pose,
    SkinnedModel const &model,
    std::vector<glm::mat4> &nodes,
    int node,
    glm::vec3 end,
    float rise)
{
    glm::vec3 const joint(model.rootFix * nodes[static_cast<size_t>(node)][3]);
    glm::vec3 const bone = end - joint;
    turnNode(pose, nodes, node, arc(bone, toHeight(bone, bone.y + rise)), 1.0f);
    computeNodeTransforms(model, pose, nodes);
}

} // namespace

std::array<int, 3> limbChain(SkinnedModel const &model, std::string_view limb)
{
    std::string const side(limb.starts_with("left") ? "left" : "right");
    bool const leg = limb.ends_with("Foot") or limb.ends_with("Shin");
    return {
        model.humanBone(side + (leg ? "UpperLeg" : "UpperArm")).value_or(-1),
        model.humanBone(side + (leg ? "LowerLeg" : "LowerArm")).value_or(-1),
        model.humanBone(side + (leg ? "Foot" : "Hand")).value_or(-1),
    };
}

glm::quat rotationOf(glm::mat4 const &transform)
{
    glm::mat3 basis(transform);
    for (glm::length_t column = 0; column < 3; ++column)
        basis[column] = glm::normalize(basis[column]);
    return glm::normalize(glm::quat_cast(basis));
}

glm::quat arc(glm::vec3 from, glm::vec3 to)
{
    // A contact at the pivot has no lever arm and cannot define a turn.
    if (glm::dot(from, from) < 1e-12f or glm::dot(to, to) < 1e-12f)
        return {1.0f, 0.0f, 0.0f, 0.0f};
    from = glm::normalize(from);
    to = glm::normalize(to);
    float const cosine = glm::dot(from, to);
    if (cosine < -0.9999f) // opposite: half a turn about any perpendicular axis
    {
        glm::vec3 axis = glm::cross(from, glm::vec3(1.0f, 0.0f, 0.0f));
        if (glm::length(axis) < 1e-3f)
            axis = glm::cross(from, glm::vec3(0.0f, 1.0f, 0.0f));
        return glm::angleAxis(glm::pi<float>(), glm::normalize(axis));
    }
    glm::vec3 const axis = glm::cross(from, to);
    return glm::normalize(glm::quat(1.0f + cosine, axis.x, axis.y, axis.z));
}

void turnNode(
    Pose &pose, std::vector<glm::mat4> const &nodes, int node, glm::quat turn, float weight)
{
    // A node's local rotation changes by its world rotation's change, seen from the node itself.
    glm::quat const world = rotationOf(nodes[static_cast<size_t>(node)]);
    NodePose &local = pose[static_cast<size_t>(node)];
    local.rotation =
        glm::slerp(local.rotation, local.rotation * glm::inverse(world) * turn * world, weight);
}

void reachLimb(
    Pose &pose,
    SkinnedModel const &model,
    std::array<int, 3> const &chain,
    glm::vec3 goal,
    std::optional<glm::vec3> pole,
    float weight,
    float softness)
{
    if (std::ranges::min(chain) < 0 or weight <= 0.0f)
        return;
    std::vector<glm::mat4> nodes;
    computeNodeTransforms(model, pose, nodes);
    glm::vec3 const root(nodes[static_cast<size_t>(chain[0])][3]);
    glm::vec3 const middle(nodes[static_cast<size_t>(chain[1])][3]);
    glm::vec3 const end(nodes[static_cast<size_t>(chain[2])][3]);
    float const upperLength = glm::length(middle - root);
    float const lowerLength = glm::length(end - middle);
    glm::vec3 const toGoal = goal - root;
    float const reach = glm::length(toGoal);
    if (upperLength < 1e-5f or lowerLength < 1e-5f or reach < 1e-5f)
        return;

    // Where the middle joint goes: the triangle's angle at the root (law of cosines), bent towards
    // the pole or as it bends now.
    float const length = upperLength + lowerLength;
    float softened = reach;
    // Soft IK: past `length - soft` the reach approaches the full length exponentially.
    if (float const soft = softness * length; soft > 0.0f and reach > length - soft)
        softened = length - soft * std::exp(-(reach - (length - soft)) / soft);
    float const distance =
        std::clamp(softened, std::abs(upperLength - lowerLength) + 1e-4f, length * 0.999f);
    glm::vec3 const aim = toGoal / reach;
    glm::vec3 bend(0.0f);
    if (pole)
        bend = *pole - aim * glm::dot(*pole, aim);
    if (glm::length(bend) < 1e-3f)
        bend = (middle - root) - aim * glm::dot(middle - root, aim);
    if (glm::length(bend) < 1e-5f)
        return;
    bend = glm::normalize(bend);
    float const cosine = std::clamp(
        (upperLength * upperLength + distance * distance - lowerLength * lowerLength) /
            (2.0f * upperLength * distance),
        -1.0f,
        1.0f);
    float const angle = std::acos(cosine);
    glm::vec3 const newMiddle =
        root + upperLength * (std::cos(angle) * aim + std::sin(angle) * bend);
    glm::vec3 const newEnd = root + aim * distance;

    glm::quat const upperSwing = arc(middle - root, newMiddle - root);
    glm::quat const lowerSwing = arc(upperSwing * (end - middle), newEnd - newMiddle);
    glm::quat const lowerWorld = upperSwing * rotationOf(nodes[static_cast<size_t>(chain[1])]);
    turnNode(pose, nodes, chain[0], upperSwing, weight);
    NodePose &lower = pose[static_cast<size_t>(chain[1])];
    lower.rotation = glm::slerp(
        lower.rotation,
        lower.rotation * glm::inverse(lowerWorld) * lowerSwing * lowerWorld,
        weight);
}

// --- LimbSurface ---

// At most kPointsPerBone of `points`: the ones furthest out in directions spread over the sphere,
// so whichever way the limb turns, the point that reaches lowest is (nearly) always among them.
// Keeping every stride-th vertex instead drops exactly those extremes now and then.
std::vector<LimbSurface::Point> LimbSurface::keepExtremes(std::vector<Point> points)
{
    if (points.size() <= kPointsPerBone)
        return points;
    glm::vec3 centre(0.0f);
    for (Point const &point : points)
        centre += point.position;
    centre /= static_cast<float>(points.size());
    std::vector<Point> kept;
    std::vector<bool> picked(points.size(), false);
    float const golden = glm::pi<float>() * (3.0f - std::sqrt(5.0f)); // the golden angle
    for (size_t idx = 0; idx != kPointsPerBone; ++idx)
    {
        float const height =
            1.0f - 2.0f * (static_cast<float>(idx) + 0.5f) / static_cast<float>(kPointsPerBone);
        float const ring = std::sqrt(std::max(0.0f, 1.0f - height * height));
        float const angle = golden * static_cast<float>(idx);
        glm::vec3 const direction(ring * std::cos(angle), height, ring * std::sin(angle));
        size_t furthest = 0;
        float best = -std::numeric_limits<float>::max();
        for (size_t point = 0; point != points.size(); ++point)
        {
            float const reach = glm::dot(points[point].position - centre, direction);
            if (reach > best)
            {
                best = reach;
                furthest = point;
            }
        }
        if (picked[furthest])
            continue;
        picked[furthest] = true;
        kept.push_back(points[furthest]);
    }
    return kept;
}

glm::vec3 LimbSurface::posed(Point const &point, std::vector<glm::mat4> const &nodes)
{
    glm::vec3 sum(0.0f);
    for (glm::length_t component = 0; component < 4; ++component)
        if (point.weights[component] > 0.0f)
            sum += point.weights[component] *
                glm::vec3(nodes[point.nodes[component]] * glm::vec4(point.local[component], 1.0f));
    return sum;
}

float LimbSurface::extent(std::vector<glm::mat4> const &nodes, int node, glm::vec3 direction) const
{
    if (node < 0 or std::cmp_greater_equal(node, d_points.size()) or
        std::cmp_greater_equal(node, nodes.size()))
        return 0.0f;
    float const length = glm::length(direction);
    if (length < 1e-5f)
        return 0.0f;
    glm::vec3 const axis = direction / length;
    glm::vec3 const joint(nodes[static_cast<size_t>(node)][3]);
    float furthest = 0.0f;
    for (Point const &point : d_points[static_cast<size_t>(node)])
        furthest = std::max(furthest, glm::dot(posed(point, nodes) - joint, axis));
    return furthest;
}

LimbSurface::LimbSurface(SkinnedModel const &model) :
    d_points(model.parents.size())
{
    // Each vertex belongs to the humanoid bone nearest above its main bone (fingers to the hand,
    // toes to the foot), unless hair or a garment's springs move it.
    std::vector<int> regions(model.parents.size(), -1);
    for (auto const &[name, node] : model.humanBones)
        if (not isFingerOrToe(name))
            regions[static_cast<size_t>(node)] = node;
    inheritNodeLabels(regions, model);
    std::vector<gfx::SkinnedVertex> const &vertices = model.mesh.skinnedVertices;
    std::vector<bool> const drawn = drawnVertices(model);
    std::vector<bool> const free =
        springJoints(model, [](SpringChain const &chain) { return not isTissue(chain); });
    // Loose clothing (a wide sleeve, a cuff) hangs away from the limb; what touches is the skin
    // and the clothing close over it.
    SkinSurface const skin(model, model.primitives, model.skinPrimitive);
    auto const touches = [&](uint32_t vertex)
    {
        if (not skin.found() or skin.onSkin(vertex))
            return true;
        std::optional<SkinSample> const under = skin.nearest(vertex);
        return under and
            glm::distance(skin.position(vertex), skin.onSurface(*under)) < kTight * skin.metre();
    };
    std::vector<glm::mat4> palette;
    computePalette(model, model.restPose, palette);
    for (uint32_t vertex = 0; vertex != vertices.size(); ++vertex)
    {
        gfx::SkinnedVertex const &skinned = vertices[vertex];
        if (not drawn[vertex] or jointShare(skinned, free) >= kFreeShare or not touches(vertex))
            continue;
        glm::length_t main = 0;
        for (glm::length_t component = 1; component < 4; ++component)
            if (skinned.weights[component] > skinned.weights[main])
                main = component;
        int const region = regions[static_cast<size_t>(model.palette[skinned.joints[main]].node)];
        if (region < 0)
            continue;
        Point point;
        for (glm::length_t component = 0; component < 4; ++component)
        {
            if (skinned.weights[component] <= 0.0f)
                continue;
            PaletteEntry const &joint = model.palette[skinned.joints[component]];
            point.local[component] = glm::vec3(joint.inverseBind * skinned.position);
            point.nodes[component] = static_cast<uint32_t>(joint.node);
            point.weights[component] = skinned.weights[component];
        }
        point.position =
            glm::vec3(blendedMatrix(palette, skinned.joints, skinned.weights) * skinned.position);
        d_points[static_cast<size_t>(region)].push_back(point);
    }
    for (std::vector<Point> &points : d_points)
        points = keepExtremes(std::move(points));
}

std::optional<glm::vec3> LimbSurface::lowestPoint(
    SkinnedModel const &model,
    std::vector<glm::mat4> const &nodes,
    int node,
    int end,
    float from,
    float to) const
{
    if (node < 0 or end < 0)
        return std::nullopt;
    glm::mat4 const world = model.rootFix * nodes[static_cast<size_t>(node)];
    glm::vec3 const joint(world[3]);
    glm::vec3 const axis = glm::vec3(model.rootFix * nodes[static_cast<size_t>(end)][3]) - joint;
    float const length = glm::dot(axis, axis);
    if (length < 1e-10f)
        return std::nullopt;
    std::optional<glm::vec3> lowest;
    for (Point const &point : d_points[static_cast<size_t>(node)])
    {
        glm::vec3 const at = glm::vec3(model.rootFix * glm::vec4(posed(point, nodes), 1.0f));
        float const along = glm::dot(at - joint, axis) / length;
        if (along >= from and along <= to and (not lowest or at.y < lowest->y))
            lowest = at;
    }
    return lowest;
}

// --- Resting limbs ---

std::optional<float> jointGap(
    SkinnedModel const &model,
    LimbSurface const &surface,
    std::vector<glm::mat4> const &nodes,
    std::array<int, 3> const &chain,
    float ground)
{
    std::optional<glm::vec3> const upper =
        surface.lowestPoint(model, nodes, chain[0], chain[1], 1.0f - kNearJoint, 1.0f);
    std::optional<glm::vec3> const lower =
        surface.lowestPoint(model, nodes, chain[1], chain[2], 0.0f, kNearJoint);
    if (not upper and not lower)
        return std::nullopt;
    float const low = std::min(
        upper ? upper->y : std::numeric_limits<float>::max(),
        lower ? lower->y : std::numeric_limits<float>::max());
    return low - ground;
}

void restOnGround(
    Pose &pose,
    SkinnedModel const &model,
    LimbSurface const &surface,
    std::array<int, 3> const &chain,
    int tip,
    float ground,
    float weight)
{
    if (std::ranges::min(chain) < 0 or weight <= 0.0f)
        return;
    std::array<glm::quat, 3> original{};
    for (size_t idx = 0; idx != chain.size(); ++idx)
        original[idx] = pose[static_cast<size_t>(chain[idx])].rotation;
    std::vector<glm::mat4> nodes;
    computeNodeTransforms(model, pose, nodes);
    for (int pass = 0; pass != kRestPasses; ++pass)
    {
        // The skin around the middle joint rests on the ground: of both segments near it, since
        // the lower one wraps around the joint too. Raising the contact point itself, rather
        // than the joint past it, settles in a step or two.
        std::optional<glm::vec3> const upper = surface.lowestPoint(
            model, nodes, chain[0], chain[1], 1.0f - kNearJoint, 1.0f + kBeyond);
        std::optional<glm::vec3> const joint =
            surface.lowestPoint(model, nodes, chain[1], chain[2], -kBeyond, kNearJoint);
        std::optional<glm::vec3> first;
        if (upper and joint)
            first = upper->y <= joint->y ? upper : joint;
        else
            first = upper ? upper : joint;
        bool adjusted = false;
        if (first and std::abs(ground - first->y) > kRestTolerance)
        {
            adjusted = true;
            raise(pose, model, nodes, chain[0], *first, ground - first->y);
        }
        // The lower segment rests along its whole length (a calf bulges more than its ends) and by
        // the hand's or foot's skin next to the joint, which turning the hand or foot hardly
        // moves.
        std::optional<glm::vec3> const segment =
            surface.lowestPoint(model, nodes, chain[1], chain[2], -kBeyond, 1.0f + kBeyond);
        std::optional<glm::vec3> const heel = tip < 0
            ? std::nullopt
            : surface.lowestPoint(model, nodes, chain[2], tip, -1.0f, kNearJoint);
        std::optional<glm::vec3> low;
        if (segment and heel)
            low = segment->y <= heel->y ? segment : heel;
        else
            low = segment ? segment : heel;
        if (low and std::abs(ground - low->y) > kRestTolerance)
        {
            adjusted = true;
            raise(pose, model, nodes, chain[1], *low, ground - low->y);
        }
        // The hand or foot turns until the rest of it, out to the fingers or toes, touches.
        if (std::optional<glm::vec3> const end =
                surface.lowestPoint(model, nodes, chain[2], tip, -1.0f, 3.0f);
            end and std::abs(ground - end->y) > kRestTolerance)
        {
            adjusted = true;
            raise(pose, model, nodes, chain[2], *end, ground - end->y);
        }
        if (not adjusted)
            break;
    }
    for (size_t idx = 0; idx != chain.size(); ++idx)
    {
        NodePose &local = pose[static_cast<size_t>(chain[idx])];
        local.rotation = glm::slerp(original[idx], local.rotation, weight);
    }
}

void turnToGround(
    Pose &pose,
    SkinnedModel const &model,
    LimbSurface const &surface,
    int node,
    int tip,
    float ground)
{
    if (node < 0 or tip < 0)
        return;
    std::vector<glm::mat4> nodes;
    computeNodeTransforms(model, pose, nodes);
    for (int pass = 0; pass != kRestPasses; ++pass)
    {
        // Beyond the joint: the joint itself is placed by the limb, the rest by turning.
        std::optional<glm::vec3> const end =
            surface.lowestPoint(model, nodes, node, tip, 0.3f, 3.0f);
        if (not end or end->y >= ground - 0.002f)
            return;
        raise(pose, model, nodes, node, *end, ground - end->y);
    }
}

void lowerHips(Pose &pose, SkinnedModel const &model, float drop)
{
    moveHips(pose, model, glm::vec3(0.0f, -drop, 0.0f));
}

void moveHips(Pose &pose, SkinnedModel const &model, glm::vec3 const &offset)
{
    int const hips = model.humanBone("hips").value_or(-1);
    if (hips < 0 or offset == glm::vec3(0.0f))
        return;
    std::vector<glm::mat4> nodes;
    computeNodeTransforms(model, pose, nodes);
    float const scale = glm::length(glm::vec3(model.rootFix[1]));
    glm::vec3 const moved = offset / scale; // in the skeleton's space
    int const parent = model.parents[static_cast<size_t>(hips)];
    glm::mat3 const toParent =
        parent >= 0 ? glm::inverse(glm::mat3(nodes[static_cast<size_t>(parent)])) : glm::mat3(1.0f);
    pose[static_cast<size_t>(hips)].translation += toParent * moved;
}

} // namespace grphx
