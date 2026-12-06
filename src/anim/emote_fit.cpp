#include "anim/emote_fit.hpp"

#include "anim/body_colliders.hpp"
#include "anim/limb_ik.hpp"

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
constexpr float kGround = 0.003f;          // metres: limbs resting on the ground keep this above it
constexpr int kHandGroundPasses = 3;       // re-measures of a hand resting on the ground
constexpr int kBodyPasses = 3;             // rounds of moving the body for out-of-reach contacts
constexpr float kReached = 0.01f;          // metres: a limb this close to its goal reached it
constexpr float kMaxHipsStep = 0.10f;      // metres the hips move per round
constexpr float kMaxSpineTurn = 0.17f;     // radians each spine bone turns per round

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

// A point in metres (after the root fix) in the skeleton's own space.
glm::vec3 toSkeleton(SkinnedModel const &model, glm::vec3 point)
{
    glm::vec4 const skeleton(glm::inverse(model.rootFix) * glm::vec4(point, 1.0f));
    return {skeleton.x, skeleton.y, skeleton.z};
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

std::pair<int, int> BodyShape::bones(std::string_view name) const
{
    Part const *found = part(name);
    return found ? std::pair(found->node, found->end) : std::pair(-1, -1);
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
    d_target(target),
    d_surface(target)
{
}

void EmoteFit::apply(
    Pose &pose,
    SkinnedModel const &target,
    SkinnedModel const &source,
    Pose const &sourcePose,
    Emote const &emote,
    std::span<ActiveContact const> contacts,
    float weight,
    bool bodyReach) const
{
    auto const tweak = target.emoteTweaks.find(emote.name);
    if (tweak != target.emoteTweaks.end())
    {
        spreadLimbs(pose, target, tweak->second, weight);
        if (not tweak->second.contacts)
            return;
    }
    kneel(pose, target, contacts);
    // Legs first: hands may touch them.
    auto const isLeg = [](ActiveContact const &active)
    { return active.contact->limb.ends_with("Foot") or active.contact->limb.ends_with("Shin"); };
    for (ActiveContact const &active : contacts)
        if (isLeg(active))
            touch(pose, target, source, sourcePose, active);
    // Before the hands: turning an arm away from the head moves its hand, which would lift a
    // placed hand off the body or push it into the floor (the head lies between the hands in
    // a floor pose). The hand contacts then bend the elbow from the separated upper arm.
    separateHeadAndArms(pose, target, weight);
    if (bodyReach)
    {
        reachWithBody(pose, target, source, sourcePose, contacts);
        return;
    }
    for (ActiveContact const &active : contacts)
        if (not isLeg(active))
            touch(pose, target, source, sourcePose, active);
}

void EmoteFit::reachWithBody(
    Pose &pose,
    SkinnedModel const &target,
    SkinnedModel const &source,
    Pose const &sourcePose,
    std::span<ActiveContact const> contacts) const
{
    std::array<int, 3> const spine{
        boneNode(target, "spine"), boneNode(target, "chest"), boneNode(target, "upperChest")};
    auto const spineBones = std::ranges::count_if(spine, [](int bone) { return bone >= 0; });
    auto const isLeg = [](ActiveContact const &active)
    { return active.contact->limb.ends_with("Foot") or active.contact->limb.ends_with("Shin"); };
    for (int pass = 0; pass <= kBodyPasses; ++pass)
    {
        // Place the hands (and, after the first round, the legs again: the body moved), and
        // note how far each fell short, weighted by how much its contact holds.
        glm::vec3 legMiss(0.0f);
        float legs = 0.0f;
        std::vector<std::pair<int, glm::vec3>> armMisses; // upper arm node, shortfall
        for (bool const legPass : {true, false})
            for (ActiveContact const &active : contacts)
            {
                if (isLeg(active) != legPass or (legPass and pass == 0))
                    continue;
                std::optional<glm::vec3> const goal =
                    touch(pose, target, source, sourcePose, active);
                if (not goal)
                    continue;
                std::array<int, 3> const chain = limbChain(target, active.contact->limb);
                glm::vec3 const end = jointPositions(target, pose)[static_cast<size_t>(chain[2])];
                glm::vec3 const miss = (*goal - end) * active.weight;
                if (glm::length(miss) < kReached)
                    continue;
                if (legPass)
                {
                    legMiss += miss;
                    legs += 1.0f;
                }
                else
                    armMisses.emplace_back(chain[0], miss);
            }
        if (pass == kBodyPasses or (legs == 0.0f and armMisses.empty()))
            return;
        if (legs > 0.0f)
        {
            glm::vec3 step = legMiss / legs;
            if (float const length = glm::length(step); length > kMaxHipsStep)
                step *= kMaxHipsStep / length;
            moveHips(pose, target, step);
        }
        if (spineBones == 0)
            continue;
        // Each shoulder moves towards its hand's goal, shared over the spine's bones; both
        // arms pull on the same spine, so each takes half.
        float const share = 0.5f / static_cast<float>(spineBones);
        for (auto const &[shoulder, miss] : armMisses)
            for (int const bone : spine)
            {
                if (bone < 0)
                    continue;
                std::vector<glm::mat4> nodes;
                computeNodeTransforms(target, pose, nodes);
                std::vector<glm::vec3> const joints = jointPositions(target, pose);
                glm::vec3 const pivot = joints[static_cast<size_t>(bone)];
                glm::vec3 const from = joints[static_cast<size_t>(shoulder)] - pivot;
                glm::quat turn = arc(from, from + miss * share);
                if (float const angle = glm::angle(turn); angle > kMaxSpineTurn)
                    turn =
                        glm::slerp(glm::quat(1.0f, 0.0f, 0.0f, 0.0f), turn, kMaxSpineTurn / angle);
                turnNode(pose, nodes, bone, turn, 1.0f);
            }
    }
}

bool EmoteFit::separateHeadAndArms(Pose &pose, SkinnedModel const &target, float weight) const
{
    if (weight <= 0.0f)
        return false;
    bool movedAny = false;
    for (int pass = 0; pass != 3; ++pass)
    {
        std::vector<glm::vec3> const joints = jointPositions(target, pose);
        std::optional<PartFrame> const head = d_target.frame(target, joints, "head");
        if (not head)
            return movedAny;
        glm::vec3 const headCentre = head->origin + 0.5f * head->length * head->along;
        float const headRadius = d_target.radius("head");
        int const leftUpper = boneNode(target, "leftUpperArm");
        int const rightUpper = boneNode(target, "rightUpperArm");
        if (leftUpper < 0 or rightUpper < 0)
            return movedAny;
        glm::vec3 const lateral = glm::normalize(
            joints[static_cast<size_t>(leftUpper)] - joints[static_cast<size_t>(rightUpper)]);
        bool moved = false;
        for (bool const left : {true, false})
        {
            std::string const name = left ? "leftUpperArm" : "rightUpperArm";
            std::optional<PartFrame> const arm = d_target.frame(target, joints, name);
            if (not arm)
                continue;
            glm::vec3 const shoulder = arm->origin;
            glm::vec3 const elbow = shoulder + arm->length * arm->along;
            Capsule const capsule{shoulder, elbow, d_target.radius(name)};
            glm::vec3 const closest = closestPoint(capsule, headCentre);
            glm::vec3 away = closest - headCentre;
            float const distance = glm::length(away);
            float const overlap = headRadius + capsule.radius - distance;
            if (overlap <= 0.0f)
                continue;
            if (distance < 1e-4f)
                away = left ? lateral : -lateral;
            else
                away /= distance;
            glm::vec3 const targetPoint = closest + away * (overlap + 0.005f);
            glm::quat const turn = arc(closest - shoulder, targetPoint - shoulder);
            std::vector<glm::mat4> nodes;
            computeNodeTransforms(target, pose, nodes);
            turnNode(pose, nodes, left ? leftUpper : rightUpper, turn, weight);
            moved = true;
            movedAny = true;
        }
        if (not moved)
            return movedAny;
    }
    return movedAny;
}

void EmoteFit::kneel(
    Pose &pose, SkinnedModel const &target, std::span<ActiveContact const> contacts) const
{
    // A shin on the ground needs its knee there. The thighs of another build may be too short or
    // too long for the hips' height, so the hips go down or up by the knees' gap, as foot IK
    // lowers the pelvis to the lower foot.
    std::vector<glm::mat4> nodes;
    computeNodeTransforms(target, pose, nodes);
    std::optional<float> drop;
    float weight = 0.0f;
    for (ActiveContact const &active : contacts)
    {
        if (not active.contact->limb.ends_with("Shin"))
            continue;
        std::optional<float> const gap =
            jointGap(target, d_surface, nodes, limbChain(target, active.contact->limb), kGround);
        if (not gap)
            continue;
        drop = std::min(drop.value_or(*gap), *gap);
        weight = std::max(weight, active.weight);
    }
    if (not drop)
        return;
    // The spine bends so the shoulders stay where the emote puts them, as a pelvis offset does.
    int const spine = boneNode(target, "spine");
    int const neck = boneNode(target, "neck");
    glm::vec3 const shoulders =
        neck >= 0 ? glm::vec3(nodes[static_cast<size_t>(neck)][3]) : glm::vec3(0.0f);
    lowerHips(pose, target, *drop * weight);
    if (spine < 0 or neck < 0)
        return;
    computeNodeTransforms(target, pose, nodes);
    glm::vec3 const base(nodes[static_cast<size_t>(spine)][3]);
    glm::vec3 const now(nodes[static_cast<size_t>(neck)][3]);
    turnNode(pose, nodes, spine, arc(now - base, shoulders - base), 1.0f);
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

std::optional<glm::vec3> EmoteFit::touch(
    Pose &pose,
    SkinnedModel const &target,
    SkinnedModel const &source,
    Pose const &sourcePose,
    ActiveContact const &active) const
{
    EmoteContact const &contact = *active.contact;
    std::array<int, 3> const chain = limbChain(target, contact.limb);
    if (std::ranges::min(chain) < 0)
        return std::nullopt;
    bool const left = contact.limb.starts_with("left");
    if (contact.limb.ends_with("Forearm") or contact.limb.ends_with("Shin"))
    {
        bool const arm = contact.limb.ends_with("Forearm");
        std::string const side = left ? "left" : "right";
        int const tip = boneNode(target, side + (arm ? "MiddleProximal" : "Toes"));
        restOnGround(pose, target, d_surface, chain, tip, kGround, active.weight);
        return std::nullopt;
    }
    int const sourceEnd = boneNode(source, contact.limb);
    if (sourceEnd < 0)
        return std::nullopt;
    std::vector<glm::vec3> const sourceJoints = jointPositions(source, sourcePose);
    std::vector<glm::vec3> const targetJoints = jointPositions(target, pose);
    glm::vec3 const effector = sourceJoints[static_cast<size_t>(sourceEnd)];
    glm::vec3 goal = targetJoints[static_cast<size_t>(chain[2])];

    auto const surfaceReach = [&](glm::vec3 direction)
    {
        std::vector<glm::mat4> const nodes = posedNodes(target, pose);
        return d_surface.extent(target, nodes, chain[2], direction);
    };
    if (contact.on == "ground") // the same height above the ground, scaled
    {
        size_t const side = left ? 0 : 1;
        float const scale = d_target.height() / d_source.height();
        if (contact.limb.ends_with("Hand"))
            // The hand's own surface rests on the ground, so a small or large hand touches and
            // both hands reach it, unlike the source joint's height scaled to this build.
            goal.y = surfaceReach(glm::vec3(0.0f, -1.0f, 0.0f)) + kGround;
        else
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
            reachLimb(
                pose,
                target,
                other,
                toSkeleton(
                    target, handsTogether(target, targetJoints, source, sourceJoints, not left)),
                std::nullopt,
                active.weight);
    }
    else // the same place on the body part, relative to its length and thickness
    {
        std::optional<PartFrame> const touched = d_source.frame(source, sourceJoints, contact.on);
        std::optional<PartFrame> const place = d_target.frame(target, targetJoints, contact.on);
        if (not touched or not place)
            return std::nullopt;
        goal =
            d_target.fromPart(*place, contact.on, d_source.toPart(*touched, contact.on, effector));
        // The joint goes on the part's surface; its hand or foot has thickness around it, so
        // move the joint out until the limb's own skin just touches instead of sinking in.
        glm::vec3 const axisPoint =
            place->origin + place->along * glm::dot(goal - place->origin, place->along);
        glm::vec3 outward = goal - axisPoint;
        if (glm::length(outward) > 1e-5f)
        {
            outward = glm::normalize(outward);
            goal += outward * (surfaceReach(-outward) + 0.005f);
        }
    }
    reachLimb(pose, target, chain, toSkeleton(target, goal), std::nullopt, active.weight);
    if (contact.on != "ground" or not contact.limb.ends_with("Hand"))
        return goal;
    // Bending the arm turns the hand, so the reach measured before it no longer holds: measure
    // the hand's lowest skin, fingers included, and correct until it rests on the ground.
    int const fingers = boneNode(target, left ? "leftMiddleProximal" : "rightMiddleProximal");
    for (int pass = 0; pass != kHandGroundPasses; ++pass)
    {
        std::vector<glm::mat4> const nodes = posedNodes(target, pose);
        std::optional<glm::vec3> const lowest =
            d_surface.lowestPoint(target, nodes, chain[2], fingers, -1.0f, 3.0f);
        if (fingers < 0 or not lowest)
            return goal;
        float const error = kGround - lowest->y;
        if (std::abs(error) < 0.002f)
            return goal;
        glm::vec3 const wrist = jointPositions(target, pose)[static_cast<size_t>(chain[2])];
        goal = wrist + glm::vec3(0.0f, error, 0.0f);
        reachLimb(pose, target, chain, toSkeleton(target, goal), std::nullopt, active.weight);
        // A bent elbow pitches the hand: keep the fingers out of the ground.
        turnToGround(pose, target, d_surface, chain[2], fingers, kGround);
    }
    return goal;
}

} // namespace grphx
