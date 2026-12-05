#include "anim/emote_fit.hpp"

#include <glm/gtc/quaternion.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <tuple>
#include <utility>

namespace grphx
{

namespace
{

constexpr float kFade = 0.08f;             // fraction of the emote a contact fades in and out over
constexpr float kSurfacePercentile = 0.8f; // of vertex distances: where a part's surface is

int boneNode(SkinnedModel const &model, std::string_view name)
{
    auto const found = model.humanBones.find(std::string(name));
    return found == model.humanBones.end() ? -1 : found->second;
}

// The humanoid bone a body part runs to: the hips to the spine, an upper leg to the lower leg.
std::string nextBone(std::string_view part)
{
    if (part == "hips")
        return "spine";
    if (part == "spine")
        return "head";
    std::string const side(part.starts_with("left") ? "left" : "right");
    constexpr std::array<std::pair<std::string_view, std::string_view>, 4> kNext{{
        {"UpperLeg", "LowerLeg"},
        {"LowerLeg", "Foot"},
        {"UpperArm", "LowerArm"},
        {"LowerArm", "Hand"},
    }};
    for (auto const &[from, to] : kNext)
        if (part.ends_with(from))
            return side + std::string(to);
    return {};
}

glm::quat rotationOf(glm::mat4 const &transform)
{
    glm::mat3 basis(transform);
    for (glm::length_t column = 0; column < 3; ++column)
        basis[column] = glm::normalize(basis[column]);
    return glm::normalize(glm::quat_cast(basis));
}

// The shortest rotation turning direction `from` into direction `to`.
glm::quat arc(glm::vec3 from, glm::vec3 to)
{
    from = glm::normalize(from);
    to = glm::normalize(to);
    float const cosine = glm::dot(from, to);
    if (cosine < -0.9999f)
    {
        glm::vec3 axis = glm::cross(from, glm::vec3(1.0f, 0.0f, 0.0f));
        if (glm::length(axis) < 1e-3f)
            axis = glm::cross(from, glm::vec3(0.0f, 1.0f, 0.0f));
        return glm::angleAxis(glm::pi<float>(), glm::normalize(axis));
    }
    glm::vec3 const axis = glm::cross(from, to);
    return glm::normalize(glm::quat(1.0f + cosine, axis.x, axis.y, axis.z));
}

// Turns `node` by `turn` (a rotation in model space), blended by `weight`.
void turnNode(
    Pose &pose, std::vector<glm::mat4> const &nodes, int node, glm::quat turn, float weight)
{
    glm::quat const world = rotationOf(nodes[static_cast<size_t>(node)]);
    NodePose &local = pose[static_cast<size_t>(node)];
    local.rotation =
        glm::slerp(local.rotation, local.rotation * glm::inverse(world) * turn * world, weight);
}

// Bends the limb `chain` (upper, lower, end) so its end reaches `goal` (metres), keeping the
// plane it bends in. Out of reach, the limb points straight at the goal.
void reach(
    Pose &pose, SkinnedModel const &model, std::array<int, 3> chain, glm::vec3 goal, float weight)
{
    std::vector<glm::mat4> nodes;
    computeNodeTransforms(model, pose, nodes);
    glm::vec3 const target(glm::inverse(model.rootFix) * glm::vec4(goal, 1.0f));
    glm::vec3 const root(nodes[static_cast<size_t>(chain[0])][3]);
    glm::vec3 const middle(nodes[static_cast<size_t>(chain[1])][3]);
    glm::vec3 const end(nodes[static_cast<size_t>(chain[2])][3]);
    float const upperLength = glm::length(middle - root);
    float const lowerLength = glm::length(end - middle);
    if (upperLength < 1e-5f or lowerLength < 1e-5f)
        return;
    glm::vec3 const toTarget = target - root;
    float const distance = std::clamp(
        glm::length(toTarget),
        std::abs(upperLength - lowerLength) + 1e-4f,
        (upperLength + lowerLength) * 0.999f);
    glm::vec3 const aim = glm::normalize(toTarget);
    glm::vec3 bend = (middle - root) - aim * glm::dot(middle - root, aim);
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

// The nodes of an arm or leg, or -1s.
std::array<int, 3> limbChain(SkinnedModel const &model, std::string_view limb)
{
    std::string const side(limb.starts_with("left") ? "left" : "right");
    bool const arm = not limb.ends_with("Foot");
    return {
        boneNode(model, side + (arm ? "UpperArm" : "UpperLeg")),
        boneNode(model, side + (arm ? "LowerArm" : "LowerLeg")),
        boneNode(model, side + (arm ? "Hand" : "Foot")),
    };
}

// Lowers the elbow and wrist independently, keeping their horizontal directions and bone lengths.
void plantForearm(
    Pose &pose,
    SkinnedModel const &model,
    std::array<int, 3> const &chain,
    int finger,
    float elbowHeight,
    float wristHeight,
    float weight)
{
    std::vector<glm::mat4> nodes;
    computeNodeTransforms(model, pose, nodes);
    auto const at = [&](int node)
    { return glm::vec3((model.rootFix * nodes[static_cast<size_t>(node)])[3]); };
    auto const toHeight = [](glm::vec3 direction, float rise)
    {
        float const length = glm::length(direction);
        glm::vec2 const horizontal(direction.x, direction.z);
        if (length < 1e-5f or glm::length(horizontal) < 1e-5f)
            return direction;
        float const y = std::clamp(rise, -0.999f * length, 0.999f * length);
        glm::vec2 const flat = glm::normalize(horizontal) * std::sqrt(length * length - y * y);
        return glm::vec3(flat.x, y, flat.y);
    };
    glm::vec3 const shoulder = at(chain[0]);
    glm::vec3 const elbow = at(chain[1]);
    glm::vec3 const wrist = at(chain[2]);
    glm::vec3 const upper = elbow - shoulder;
    glm::vec3 const lower = wrist - elbow;
    if (glm::length(upper) < 1e-5f or glm::length(lower) < 1e-5f)
        return;
    glm::vec3 const plantedUpper = toHeight(upper, elbowHeight - shoulder.y);
    glm::vec3 const plantedLower = toHeight(lower, wristHeight - shoulder.y - plantedUpper.y);
    turnNode(pose, nodes, chain[0], arc(upper, plantedUpper), weight);
    computeNodeTransforms(model, pose, nodes);
    turnNode(pose, nodes, chain[1], arc(at(chain[2]) - at(chain[1]), plantedLower), weight);
    if (finger < 0)
        return;
    computeNodeTransforms(model, pose, nodes);
    glm::vec3 const hand = at(finger) - at(chain[2]);
    glm::vec3 const flat(hand.x, 0.0f, hand.z);
    if (glm::length(flat) > 1e-5f)
        turnNode(pose, nodes, chain[2], arc(hand, flat), weight);
}

int mainBone(SkinnedModel const &model, gfx::SkinnedVertex const &vertex)
{
    glm::length_t strongest = 0;
    for (glm::length_t component = 1; component < 4; ++component)
        if (vertex.weights[component] > vertex.weights[strongest])
            strongest = component;
    return model.palette[vertex.joints[strongest]].node;
}

float percentile(std::vector<float> values, float fallback)
{
    if (values.size() < 8)
        return fallback;
    auto const nth = values.begin() +
        static_cast<std::ptrdiff_t>(kSurfacePercentile * static_cast<float>(values.size() - 1));
    std::ranges::nth_element(values, nth);
    return std::max(*nth, 0.01f);
}

// Turns the upper arms or legs apart by the tweak's degrees (towards each other below 0).
void spreadLimbs(Pose &pose, SkinnedModel const &model, EmoteTweak const &tweak, float weight)
{
    for (bool const arms : {true, false})
    {
        float const degrees = arms ? tweak.armSpread : tweak.legSpread;
        if (degrees == 0.0f)
            continue;
        std::vector<glm::mat4> nodes;
        computeNodeTransforms(model, pose, nodes);
        std::vector<glm::vec3> const joints = jointPositions(model, pose);
        int const leftUpper = boneNode(model, arms ? "leftUpperArm" : "leftUpperLeg");
        int const rightUpper = boneNode(model, arms ? "rightUpperArm" : "rightUpperLeg");
        int const leftLower = boneNode(model, arms ? "leftLowerArm" : "leftLowerLeg");
        int const rightLower = boneNode(model, arms ? "rightLowerArm" : "rightLowerLeg");
        int const hips = boneNode(model, "hips");
        int const head = boneNode(model, "head");
        if (std::min({leftUpper, rightUpper, leftLower, rightLower, hips, head}) < 0)
            continue;
        auto const at = [&](int node) { return joints[static_cast<size_t>(node)]; };
        glm::vec3 const lateral = glm::normalize(at(leftUpper) - at(rightUpper));
        glm::vec3 const up = glm::normalize(at(head) - at(hips));
        glm::vec3 const front = glm::normalize(glm::cross(lateral, up));
        for (auto const &[upper, lower, outward] :
             {std::tuple{leftUpper, leftLower, lateral},
              std::tuple{rightUpper, rightLower, -lateral}})
        {
            glm::vec3 const limb = at(lower) - at(upper);
            glm::quat turn = glm::angleAxis(glm::radians(degrees), front);
            bool const inward = glm::dot(turn * limb, outward) < glm::dot(limb, outward);
            if (inward == (degrees > 0.0f)) // turned the wrong way
                turn = glm::angleAxis(-glm::radians(degrees), front);
            turnNode(pose, nodes, upper, turn, weight);
        }
    }
}

} // namespace

std::vector<glm::vec3> jointPositions(SkinnedModel const &model, Pose const &pose)
{
    std::vector<glm::mat4> nodes;
    computeNodeTransforms(model, pose, nodes);
    std::vector<glm::vec3> positions;
    positions.reserve(nodes.size());
    for (glm::mat4 const &node : nodes)
        positions.emplace_back(model.rootFix * node[3]);
    return positions;
}

std::vector<ActiveContact> activeContacts(Emote const &emote, float fraction, float weight)
{
    std::vector<ActiveContact> active;
    for (EmoteContact const &contact : emote.contacts)
    {
        if (fraction < contact.from or fraction > contact.to)
            continue;
        float const fade = std::min(kFade, 0.25f * (contact.to - contact.from));
        float const in = contact.from <= 0.0f
            ? 1.0f
            : glm::smoothstep(contact.from, contact.from + fade, fraction);
        float const out = contact.to >= 1.0f
            ? 1.0f
            : 1.0f - glm::smoothstep(contact.to - fade, contact.to, fraction);
        if (float const strength = in * out * weight; strength > 0.0f)
            active.push_back({&contact, strength});
    }
    return active;
}

// --- BodyShape ---

BodyShape::BodyShape(SkinnedModel const &model)
{
    std::vector<glm::vec3> const joints = jointPositions(model, model.restPose);
    std::vector<glm::mat4> palette;
    computePalette(model, model.restPose, palette);
    std::vector<glm::vec3> surface;
    std::vector<int> bones;
    float low = std::numeric_limits<float>::max();
    float high = std::numeric_limits<float>::lowest();
    for (gfx::SkinnedVertex const &vertex : model.mesh.skinnedVertices)
    {
        glm::mat4 matrix(0.0f);
        for (glm::length_t component = 0; component < 4; ++component)
            matrix += palette[vertex.joints[component]] * vertex.weights[component];
        glm::vec3 const position(model.rootFix * matrix * vertex.position);
        surface.push_back(position);
        bones.push_back(mainBone(model, vertex));
        low = std::min(low, position.y);
        high = std::max(high, position.y);
    }
    d_height = surface.empty() ? 1.0f : std::max(high - low, 0.1f);
    for (size_t side = 0; side < 2; ++side)
        if (int const foot = boneNode(model, side == 0 ? "leftFoot" : "rightFoot"); foot >= 0)
            d_ankles[side] = joints[static_cast<size_t>(foot)].y;
    for (std::string_view const name : kContactTargets)
        measurePart(model, joints, surface, bones, name);
}

void BodyShape::measurePart(
    SkinnedModel const &model,
    std::vector<glm::vec3> const &joints,
    std::vector<glm::vec3> const &surface,
    std::vector<int> const &bones,
    std::string_view name)
{
    int const node = boneNode(model, name);
    if (node < 0)
        return;
    Part part{.node = node, .end = boneNode(model, nextBone(name))};
    // The nodes along the part: the part's bone and those between it and the next bone.
    std::vector<int> path{node};
    for (int parent = part.end >= 0 ? model.parents[static_cast<size_t>(part.end)] : -1;
         parent >= 0 and parent != node;
         parent = model.parents[static_cast<size_t>(parent)])
        path.push_back(parent);
    std::vector<glm::vec3> points;
    for (size_t idx = 0; idx != surface.size(); ++idx)
        if (std::ranges::find(path, bones[idx]) != path.end())
            points.push_back(surface[idx]);

    d_parts[std::string(name)] = part; // so that frame() finds it
    std::optional<PartFrame> frame = this->frame(model, joints, name);
    if (not frame)
    {
        d_parts.erase(std::string(name));
        return;
    }
    if (part.end < 0) // the head: up to the crown
    {
        std::vector<float> heights;
        heights.reserve(points.size());
        for (glm::vec3 const &point : points)
            heights.push_back(glm::dot(point - frame->origin, frame->along));
        part.length = percentile(heights, 0.12f * d_height) / kSurfacePercentile;
        frame->length = part.length;
    }
    std::vector<float> sides;
    std::vector<float> fronts;
    for (glm::vec3 const &point : points)
    {
        glm::vec3 const offset = point - frame->origin;
        float const along = glm::dot(offset, frame->along);
        if (along < 0.0f or along > frame->length)
            continue;
        sides.push_back(std::abs(glm::dot(offset, frame->side)));
        fronts.push_back(std::abs(glm::dot(offset, frame->front)));
    }
    part.side = percentile(sides, 0.04f * d_height);
    part.front = percentile(fronts, 0.04f * d_height);
    d_parts[std::string(name)] = part;
}

BodyShape::Part const *BodyShape::part(std::string_view name) const
{
    auto const found = d_parts.find(name);
    return found == d_parts.end() ? nullptr : &found->second;
}

float BodyShape::radius(std::string_view name) const
{
    Part const *found = part(name);
    return found ? 0.5f * (found->side + found->front) : 0.025f * d_height;
}

std::optional<PartFrame> BodyShape::frame(
    SkinnedModel const &model, std::vector<glm::vec3> const &joints, std::string_view name) const
{
    Part const *found = part(name);
    bool const lower = name == "hips" or name.ends_with("Leg");
    int const left = boneNode(model, lower ? "leftUpperLeg" : "leftUpperArm");
    int const right = boneNode(model, lower ? "rightUpperLeg" : "rightUpperArm");
    int const hips = boneNode(model, "hips");
    int const head = boneNode(model, "head");
    if (not found or left < 0 or right < 0 or hips < 0 or head < 0)
        return std::nullopt;
    auto const at = [&](int index) { return joints[static_cast<size_t>(index)]; };
    PartFrame frame{.origin = at(found->node)};
    glm::vec3 const along =
        found->end >= 0 ? at(found->end) - at(found->node) : at(head) - at(hips);
    if (glm::length(along) < 1e-5f)
        return std::nullopt;
    frame.along = glm::normalize(along);
    frame.length = found->end >= 0 ? glm::length(along) : found->length;
    glm::vec3 const front = glm::cross(at(left) - at(right), frame.along);
    if (glm::length(front) < 1e-5f)
        return std::nullopt;
    frame.front = glm::normalize(front);
    frame.side = glm::cross(frame.along, frame.front);
    return frame;
}

glm::vec3 BodyShape::toPart(PartFrame const &frame, std::string_view name, glm::vec3 point) const
{
    Part const *found = part(name);
    glm::vec3 const offset = point - frame.origin;
    return {
        glm::dot(offset, frame.along) / std::max(frame.length, 1e-4f),
        glm::dot(offset, frame.side) / (found ? found->side : 0.1f),
        glm::dot(offset, frame.front) / (found ? found->front : 0.1f),
    };
}

glm::vec3 BodyShape::fromPart(PartFrame const &frame, std::string_view name, glm::vec3 place) const
{
    Part const *found = part(name);
    return frame.origin + frame.along * (place.x * frame.length) +
        frame.side * (place.y * (found ? found->side : 0.1f)) +
        frame.front * (place.z * (found ? found->front : 0.1f));
}

float BodyShape::clearance(PartFrame const &frame, std::string_view name, glm::vec3 point) const
{
    Part const *found = part(name);
    if (not found)
        return std::numeric_limits<float>::max();
    glm::vec3 const place = toPart(frame, name, point);
    float const beyond = std::max({-place.x, place.x - 1.0f, 0.0f}) * frame.length;
    float const thickness = radius(name);
    float const around = (glm::length(glm::vec2(place.y, place.z)) - 1.0f) * thickness;
    if (beyond == 0.0f)
        return around;
    return glm::length(glm::vec2(beyond, std::max(around, 0.0f)));
}

// --- EmoteFit ---

EmoteFit::EmoteFit(SkinnedModel const &source, SkinnedModel const &target) :
    d_source(source),
    d_target(target)
{
}

void EmoteFit::apply(
    Pose &pose,
    SkinnedModel const &target,
    SkinnedModel const &source,
    Pose const &sourcePose,
    Emote const &emote,
    std::span<ActiveContact const> contacts,
    float weight) const
{
    auto const tweak = target.emoteTweaks.find(emote.name);
    if (tweak != target.emoteTweaks.end())
    {
        spreadLimbs(pose, target, tweak->second, weight);
        if (not tweak->second.contacts)
            return;
    }
    // Feet first: hands may touch the legs.
    for (bool const feet : {true, false})
        for (ActiveContact const &active : contacts)
            if (active.contact->limb.ends_with("Foot") == feet)
                touch(pose, target, source, sourcePose, active);
}

glm::vec3 EmoteFit::handsTogether(
    SkinnedModel const &target,
    std::vector<glm::vec3> const &targetJoints,
    SkinnedModel const &source,
    std::vector<glm::vec3> const &sourceJoints,
    bool left) const
{
    int const targetLeft = boneNode(target, "leftHand");
    int const targetRight = boneNode(target, "rightHand");
    int const sourceLeft = boneNode(source, "leftHand");
    int const sourceRight = boneNode(source, "rightHand");
    glm::vec3 const current = targetJoints[static_cast<size_t>(left ? targetLeft : targetRight)];
    std::optional<PartFrame> const from = d_source.frame(source, sourceJoints, "spine");
    std::optional<PartFrame> const to = d_target.frame(target, targetJoints, "spine");
    if (not from or not to)
        return current;
    // The hands keep the mannequin's distance and direction between them, scaled to the
    // character, around where the character's hands are now.
    glm::vec3 const apart = sourceJoints[static_cast<size_t>(sourceRight)] -
        sourceJoints[static_cast<size_t>(sourceLeft)];
    float const scale = d_target.height() / d_source.height();
    glm::vec3 const mapped = scale *
        (glm::dot(apart, from->along) * to->along + glm::dot(apart, from->side) * to->side +
         glm::dot(apart, from->front) * to->front);
    glm::vec3 const middle = 0.5f *
        (targetJoints[static_cast<size_t>(targetLeft)] +
         targetJoints[static_cast<size_t>(targetRight)]);
    return middle + (left ? -0.5f : 0.5f) * mapped;
}

void EmoteFit::touch(
    Pose &pose,
    SkinnedModel const &target,
    SkinnedModel const &source,
    Pose const &sourcePose,
    ActiveContact const &active) const
{
    EmoteContact const &contact = *active.contact;
    std::array<int, 3> const chain = limbChain(target, contact.limb);
    if (std::ranges::min(chain) < 0)
        return;
    bool const left = contact.limb.starts_with("left");
    if (contact.limb.ends_with("Forearm"))
    {
        float const radius = d_target.radius(left ? "leftLowerArm" : "rightLowerArm");
        int const finger = boneNode(target, left ? "leftMiddleProximal" : "rightMiddleProximal");
        plantForearm(pose, target, chain, finger, radius, 0.9f * radius, active.weight);
        return;
    }
    int const sourceEnd = boneNode(source, contact.limb);
    if (sourceEnd < 0)
        return;
    std::vector<glm::vec3> const sourceJoints = jointPositions(source, sourcePose);
    std::vector<glm::vec3> const targetJoints = jointPositions(target, pose);
    glm::vec3 const effector = sourceJoints[static_cast<size_t>(sourceEnd)];
    glm::vec3 goal = targetJoints[static_cast<size_t>(chain[2])];

    if (contact.on == "ground") // the same height above the ground, scaled
    {
        size_t const side = left ? 0 : 1;
        float const scale = d_target.height() / d_source.height();
        goal.y = contact.limb.ends_with("Foot")
            ? d_target.ankle(side) + (effector.y - d_source.ankle(side)) * scale
            : effector.y * scale;
    }
    else if (contact.on == "otherHand")
    {
        goal = handsTogether(target, targetJoints, source, sourceJoints, left);
        // The other hand meets it halfway.
        std::array<int, 3> const other = limbChain(target, left ? "rightHand" : "leftHand");
        if (std::ranges::min(other) >= 0)
            reach(
                pose,
                target,
                other,
                handsTogether(target, targetJoints, source, sourceJoints, not left),
                active.weight);
    }
    else // the same place on the body part, relative to its length and thickness
    {
        std::optional<PartFrame> const touched = d_source.frame(source, sourceJoints, contact.on);
        std::optional<PartFrame> const place = d_target.frame(target, targetJoints, contact.on);
        if (not touched or not place)
            return;
        goal =
            d_target.fromPart(*place, contact.on, d_source.toPart(*touched, contact.on, effector));
    }
    reach(pose, target, chain, goal, active.weight);
}

} // namespace grphx
