#include "anim/bone_cloth.hpp"

#include <glm/gtc/quaternion.hpp>
#include <glm/gtx/norm.hpp>
#include <glm/gtx/quaternion.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

namespace grphx
{

namespace
{

// The simulation. The constraints treat every free point as of unit mass, so the cloth's
// response doesn't depend on how the strands are spaced; compliances are in metres per newton
// per kilogram.
constexpr float kSubstep = 1.0f / 600.0f; // seconds: small steps make a stiff cloth stable
constexpr int kMaxSubsteps = 24;
constexpr float kMaxStep = 1.0f / 20.0f;     // a longer frame is simulated as this long
constexpr float kStructureCompliance = 0.0f; // the bones: their lengths are fixed
// Across the strands the fabric doesn't stretch, but pushed together, sheared or bent it gives,
// so the garment folds and drapes instead of standing like a tube.
constexpr float kAcrossCompress = 1e-3f;
constexpr float kShearCompliance = 1e-3f;
constexpr float kBendCompliance = 1e-5f;
constexpr float kBendAcrossCompliance = 1e-3f;
// The drive back to the animated shape: stiff near the root, loose at the hem. Its stiffness is
// an acceleration per metre of distance (1 / compliance).
constexpr float kRootDrive = 300.0f;
constexpr float kHemDrive = 30.0f;
constexpr float kDriveDamping = 0.4f; // of critical: the hem swings and settles
constexpr float kMaxStray = 1.0f;     // metres the hem may stray from its animated place
constexpr float kDamping = 0.5f;      // per second, on each point's own velocity
constexpr float kAirDrag = 0.15f;     // N s^2 / m^4: half the air density times the drag
constexpr float kBodyFriction = 0.25f;
constexpr float kGroundFriction = 0.6f;
constexpr float kGravity = 9.81f;
constexpr float kGround = 0.005f; // metres above the soles
constexpr float kTeleport = 0.6f; // metres a point may jump in a frame before a reset
constexpr int kFitIterations = 12;
constexpr float kSettleStep = 1.0f / 60.0f;

glm::quat rotationOf(glm::mat4 const &matrix)
{
    return glm::normalize(
        glm::quat_cast(
            glm::mat3(
                glm::normalize(glm::vec3(matrix[0])),
                glm::normalize(glm::vec3(matrix[1])),
                glm::normalize(glm::vec3(matrix[2])))));
}

// An orthonormal frame along `along`, turned towards `side`; none when they are parallel.
std::optional<glm::mat3> frameOf(glm::vec3 const &along, glm::vec3 const &side)
{
    float const length = glm::length(along);
    if (length < 1e-6f)
        return std::nullopt;
    glm::vec3 const first = along / length;
    glm::vec3 const across = side - first * glm::dot(side, first);
    float const width = glm::length(across);
    if (width < 1e-6f)
        return std::nullopt;
    glm::vec3 const second = across / width;
    return glm::mat3(first, second, glm::cross(first, second));
}

// One XPBD distance constraint between two points, with inverse masses `w1` and `w2`.
void solveDistance(glm::vec3 &first, glm::vec3 &second, float w1, float w2, float rest, float tilde)
{
    float const weights = w1 + w2 + tilde;
    if (weights <= 0.0f)
        return;
    glm::vec3 const delta = second - first;
    float const length = glm::length(delta);
    if (length < 1e-7f)
        return;
    glm::vec3 const correction = delta * ((length - rest) / (length * weights));
    first += w1 * correction;
    second -= w2 * correction;
}

// Slides `point` less along a surface it was pushed out of: `moved` is its motion this substep
// relative to the surface, `depth` how far it was pushed.
void rub(glm::vec3 &point, glm::vec3 const &normal, glm::vec3 const &moved, float depth, float mu)
{
    glm::vec3 const slide = moved - normal * glm::dot(moved, normal);
    float const length = glm::length(slide);
    if (length < 1e-7f)
        return;
    point -= slide * std::min(mu * depth / length, 1.0f);
}

// The body capsules, in the world.
std::vector<Capsule>
bodyCapsules(BoneClothRig const &rig, std::span<glm::mat4 const> world, float scale)
{
    std::vector<Capsule> capsules;
    capsules.reserve(rig.colliders().size());
    for (BoneClothRig::Collider const &collider : rig.colliders())
    {
        glm::mat4 const &frame = world[static_cast<size_t>(collider.node)];
        if (collider.end >= 0)
            capsules.push_back(
                {glm::vec3(frame[3]),
                 glm::vec3(world[static_cast<size_t>(collider.end)][3]),
                 collider.radius * scale});
        else
            capsules.push_back(
                {glm::vec3(frame * glm::vec4(collider.offset, 1.0f)),
                 glm::vec3(frame * glm::vec4(collider.tail, 1.0f)),
                 collider.radius * scale});
    }
    return capsules;
}

// Pushes `point` (with radius `radius`) out of the capsules, by at most what it kept clear at
// rest; returns the deepest push and its normal through `normal`.
void pushOut(
    glm::vec3 &point,
    float radius,
    std::span<Capsule const> capsules,
    std::span<float const> clearance,
    glm::vec3 const &before,
    std::span<Capsule const> previous,
    float friction)
{
    for (size_t idx = 0; idx != capsules.size(); ++idx)
    {
        Capsule const &capsule = capsules[idx];
        glm::vec3 const centre = closestPoint(capsule, point);
        glm::vec3 const offset = point - centre;
        float const distance = glm::length(offset);
        float const separation = (capsule.radius + radius) * clearance[idx];
        if (distance >= separation or distance < 1e-6f)
            continue;
        glm::vec3 const outward = offset / distance;
        point += outward * (separation - distance);
        if (previous.size() == capsules.size())
        {
            // Relative to the body, which moved since the last substep.
            glm::vec3 const carried =
                closestPoint(capsule, before) - closestPoint(previous[idx], before);
            rub(point, outward, point - before - carried, separation - distance, friction);
        }
    }
}

} // namespace

void BoneCloth::reset()
{
    d_world.clear();
    d_velocity.clear();
    d_goal.clear();
    d_capsules.clear();
}

void BoneCloth::update(Pose &pose, SkinnedModel const &model, glm::mat4 const &toWorld, float dt)
{
    BoneClothRig const &rig = model.cloth;
    if (rig.empty())
        return;
    std::vector<glm::mat4> animated;
    computeNodeTransforms(model, pose, animated);
    for (glm::mat4 &node : animated)
        node = toWorld * node;
    std::span<BoneClothRig::Point const> const points = rig.points();
    std::vector<glm::vec3> goal(points.size());
    for (size_t idx = 0; idx != points.size(); ++idx)
    {
        BoneClothRig::Point const &point = points[idx];
        glm::mat4 const &frame = animated[static_cast<size_t>(point.node)];
        goal[idx] =
            point.end ? glm::vec3(frame * glm::vec4(point.tail, 1.0f)) : glm::vec3(frame[3]);
    }
    // What the drive pulls to: the animated shape, but hanging as it would from an upright body,
    // more so further down (garments are styled standing; on all fours a coat falls, it does not
    // keep pointing along the back).
    std::vector<glm::vec3> target = goal;
    glm::vec3 const worldUp = glm::normalize(glm::vec3(toWorld[1]));
    for (size_t strand = 0; strand != rig.strands().size(); ++strand)
    {
        auto const &[parent, restUp] = rig.hangsFrom()[strand];
        if (parent < 0)
            continue;
        glm::vec3 const bodyUp =
            glm::normalize(glm::mat3(animated[static_cast<size_t>(parent)]) * restUp);
        glm::quat const upright = glm::rotation(bodyUp, worldUp);
        std::vector<uint32_t> const &chain = rig.strands()[strand];
        glm::vec3 const pivot = goal[chain.front()];
        for (uint32_t const idx : chain)
            target[idx] = pivot +
                glm::slerp(glm::quat(1.0f, 0.0f, 0.0f, 0.0f), upright, points[idx].freedom) *
                    (goal[idx] - pivot);
    }
    float const scale = maxScale(toWorld) / maxScale(model.rootFix);
    std::vector<Capsule> capsules = bodyCapsules(rig, animated, scale);
    glm::vec3 const up = glm::normalize(glm::vec3(toWorld[1]));
    float const ground =
        glm::dot(up, glm::vec3(toWorld * glm::inverse(model.rootFix)[3])) + kGround * scale;

    // A jump no motion makes (a cut, a respawn) starts over from the static fit.
    bool live =
        dt > 0.0f and d_world.size() == points.size() and d_capsules.size() == capsules.size();
    for (size_t idx = 0; live and idx != points.size(); ++idx)
        live = glm::distance(d_goal[idx], target[idx]) < kTeleport * scale;
    if (live)
        simulate(rig, target, capsules, up, ground, std::min(dt, kMaxStep));
    else
    {
        d_world = target;
        d_velocity.assign(points.size(), glm::vec3(0.0f));
        d_capsules = capsules;
        fit(rig, up, ground);
    }
    d_capsules = std::move(capsules);
    turnBones(pose, model, toWorld, animated, goal);
    d_goal = std::move(target);
}

// The animated shape pushed out of the body and the ground, the links keeping their lengths.
void BoneCloth::fit(BoneClothRig const &rig, glm::vec3 const &up, float ground)
{
    std::span<BoneClothRig::Point const> const points = rig.points();
    size_t const colliders = d_capsules.size();
    for (int iteration = 0; iteration != kFitIterations; ++iteration)
    {
        for (BoneClothRig::Link const &link : rig.structure())
            solveDistance(
                d_world[link.first],
                d_world[link.second],
                points[link.first].held ? 0.0f : 1.0f,
                points[link.second].held ? 0.0f : 1.0f,
                link.length,
                0.0f);
        for (size_t idx = 0; idx != points.size(); ++idx)
        {
            if (points[idx].held)
                continue;
            pushOut(
                d_world[idx],
                points[idx].radius,
                d_capsules,
                rig.clearance().subspan(idx * colliders, colliders),
                d_world[idx],
                {},
                0.0f);
            float const height = glm::dot(d_world[idx], up) - ground - points[idx].radius;
            if (height < 0.0f)
                d_world[idx] -= up * height;
        }
    }
}

void BoneCloth::simulate(
    BoneClothRig const &rig,
    std::span<glm::vec3 const> goal,
    std::span<Capsule const> capsules,
    glm::vec3 const &up,
    float ground,
    float dt)
{
    std::span<BoneClothRig::Point const> const points = rig.points();
    size_t const count = points.size();
    int const steps = std::clamp(static_cast<int>(std::ceil(dt / kSubstep)), 1, kMaxSubsteps);
    float const h = dt / static_cast<float>(steps);
    float const h2 = h * h;
    float const keep = std::exp(-kDamping * h);
    glm::vec3 const gravity = -kGravity * up;
    size_t const colliders = capsules.size();

    // Per point: the drive's stiffness and damping.
    std::vector<float> drive(count);
    std::vector<float> settle(count);
    for (size_t idx = 0; idx != count; ++idx)
    {
        drive[idx] =
            std::exp(glm::mix(std::log(kRootDrive), std::log(kHemDrive), points[idx].freedom));
        settle[idx] = 2.0f * kDriveDamping * std::sqrt(drive[idx]);
    }
    auto const inverse = [&](uint32_t idx) { return points[idx].held ? 0.0f : 1.0f; };
    // `compress` is the compliance against pushing together, `stretch` against pulling apart.
    auto const solve = [&](std::span<BoneClothRig::Link const> links, float stretch, float compress)
    {
        for (BoneClothRig::Link const &link : links)
        {
            float const length = glm::distance(d_world[link.first], d_world[link.second]);
            solveDistance(
                d_world[link.first],
                d_world[link.second],
                inverse(link.first),
                inverse(link.second),
                link.length,
                (length < link.length ? compress : stretch) / h2);
        }
    };

    std::vector<glm::vec3> before(count);
    std::vector<glm::vec3> target(count);
    std::vector<glm::vec3> push(count);
    std::vector<Capsule> bodies(d_capsules.begin(), d_capsules.end());
    std::vector<Capsule> previousBodies;
    for (int step = 1; step <= steps; ++step)
    {
        float const along = static_cast<float>(step) / static_cast<float>(steps);
        previousBodies = bodies;
        for (size_t idx = 0; idx != count; ++idx)
            target[idx] = glm::mix(d_goal[idx], goal[idx], along);
        for (size_t idx = 0; idx != colliders; ++idx)
            bodies[idx] = {
                glm::mix(d_capsules[idx].start, capsules[idx].start, along),
                glm::mix(d_capsules[idx].end, capsules[idx].end, along),
                capsules[idx].radius};

        // Air: pressure drag on each triangle against its motion through still air.
        std::ranges::fill(push, glm::vec3(0.0f));
        for (std::array<uint32_t, 3> const &triangle : rig.triangles())
        {
            glm::vec3 const a = d_world[triangle[0]];
            glm::vec3 const cross = glm::cross(d_world[triangle[1]] - a, d_world[triangle[2]] - a);
            float const twice = glm::length(cross);
            if (twice < 1e-9f)
                continue;
            glm::vec3 const normal = cross / twice;
            glm::vec3 const velocity =
                (d_velocity[triangle[0]] + d_velocity[triangle[1]] + d_velocity[triangle[2]]) /
                3.0f;
            float const across = glm::dot(velocity, normal);
            glm::vec3 const force =
                -kAirDrag * 0.5f * twice * across * std::abs(across) * normal / 3.0f;
            for (uint32_t const corner : triangle)
                push[corner] += force;
        }

        // Predict: momentum, gravity and air move the free points; the roots follow the body.
        for (size_t idx = 0; idx != count; ++idx)
        {
            before[idx] = d_world[idx];
            if (points[idx].held)
            {
                d_world[idx] = target[idx];
                continue;
            }
            // The drive's damping settles the motion relative to the animation's own.
            glm::vec3 const carried = (goal[idx] - d_goal[idx]) / dt;
            glm::vec3 velocity = carried + (d_velocity[idx] - carried) * std::exp(-settle[idx] * h);
            // Drag slows a point's motion across the air at most to rest, never reverses it.
            glm::vec3 const dragged = velocity + push[idx] / points[idx].mass * h;
            velocity = glm::dot(dragged, velocity) < 0.0f ? glm::vec3(0.0f) : dragged;
            d_velocity[idx] = velocity * keep + gravity * h;
            d_world[idx] += d_velocity[idx] * h;
        }

        // Constraints, once per substep (small steps beat many iterations).
        for (size_t idx = 0; idx != count; ++idx)
        {
            BoneClothRig::Point const &point = points[idx];
            if (point.held)
                continue;
            // The drive pulls to the animated place. Gravity is not offset: the strands hang
            // from their roots at their own lengths, so standing they rest in the authored drape,
            // and when the body tips over the garment falls instead of keeping the body's shape.
            d_world[idx] += (target[idx] - d_world[idx]) / (1.0f + 1.0f / (drive[idx] * h2));
            glm::vec3 const away = d_world[idx] - target[idx];
            float const reach = kMaxStray * point.freedom + 0.01f;
            if (float const distance = glm::length(away); distance > reach)
                d_world[idx] = target[idx] + away * (reach / distance);
            // No farther from the root than the strand between them (a long-range attachment).
            glm::vec3 const hanging = d_world[idx] - d_world[point.anchor];
            if (float const distance = glm::length(hanging); distance > point.hang)
                d_world[idx] = d_world[point.anchor] + hanging * (point.hang / distance);
        }
        solve(rig.structure(), kStructureCompliance, kStructureCompliance);
        solve(rig.across(), kStructureCompliance, kAcrossCompress);
        solve(rig.shear(), kShearCompliance, kShearCompliance);
        solve(rig.bending(), kBendCompliance, kBendCompliance);
        solve(rig.bendingAcross(), kBendAcrossCompliance, kBendAcrossCompliance);

        // Collisions last, so nothing ends a substep inside the body or the ground.
        for (size_t idx = 0; idx != count; ++idx)
        {
            if (points[idx].held)
                continue;
            glm::vec3 &point = d_world[idx];
            pushOut(
                point,
                points[idx].radius,
                bodies,
                rig.clearance().subspan(idx * colliders, colliders),
                before[idx],
                previousBodies,
                kBodyFriction);
            float const height = glm::dot(point, up) - ground - points[idx].radius;
            if (height < 0.0f)
            {
                point -= up * height;
                rub(point, up, point - before[idx], -height, kGroundFriction);
            }
        }

        for (size_t idx = 0; idx != count; ++idx)
            d_velocity[idx] = (d_world[idx] - before[idx]) / h;
    }
}

// Turns each garment bone, from the root down, so it points at the next point and keeps its
// twist towards the neighbouring strand: the rotation that takes the animated bone and its side
// to the simulated ones.
void BoneCloth::turnBones(
    Pose &pose,
    SkinnedModel const &model,
    glm::mat4 const &toWorld,
    std::span<glm::mat4 const> animated,
    std::span<glm::vec3 const> goal) const
{
    std::span<BoneClothRig::Point const> const points = model.cloth.points();
    for (std::vector<uint32_t> const &strand : model.cloth.strands())
    {
        int const root = points[strand.front()].node;
        int const parent = model.parents[static_cast<size_t>(root)];
        glm::mat4 parentWorld = parent >= 0 ? animated[static_cast<size_t>(parent)] : toWorld;
        for (size_t level = 0; level + 1 < strand.size(); ++level)
        {
            uint32_t const here = strand[level];
            uint32_t const next = strand[level + 1];
            auto const node = static_cast<size_t>(points[here].node);
            glm::mat4 const jointWorld = parentWorld * nodeMatrix(pose[node]);
            // How the joint is turned already by the bones above it.
            glm::quat const carried =
                rotationOf(jointWorld) * glm::inverse(rotationOf(animated[node]));
            glm::vec3 const bone = carried * (goal[next] - goal[here]);
            glm::vec3 const wanted = d_world[next] - glm::vec3(jointWorld[3]);
            glm::quat turn = glm::rotation(glm::normalize(bone), glm::normalize(wanted));
            // The twist: across to the neighbouring strands. Between both neighbours (a central
            // difference) neighbouring bones agree on it, so a seam between them stays closed.
            auto const [first, second] = points[here].sides;
            if (first >= 0)
            {
                auto const a = static_cast<size_t>(first);
                size_t const b = second >= 0 ? static_cast<size_t>(second) : here;
                std::optional<glm::mat3> const from = frameOf(bone, carried * (goal[a] - goal[b]));
                std::optional<glm::mat3> const to = frameOf(wanted, d_world[a] - d_world[b]);
                if (from and to)
                    turn = glm::quat_cast(*to * glm::transpose(*from));
            }
            glm::quat const world = glm::normalize(turn * rotationOf(jointWorld));
            pose[node].rotation = glm::normalize(glm::inverse(rotationOf(parentWorld)) * world);
            parentWorld = parentWorld * nodeMatrix(pose[node]);
        }
    }
}

void BoneCloth::settle(
    Pose const &pose, SkinnedModel const &model, glm::mat4 const &toWorld, float seconds)
{
    reset();
    auto const steps = static_cast<int>(std::ceil(seconds / kSettleStep));
    for (int step = 0; step <= steps; ++step)
    {
        Pose held = pose;
        update(held, model, toWorld, step > 0 ? kSettleStep : 0.0f);
    }
}

ClothPenetration BoneCloth::penetration(SkinnedModel const &model) const
{
    BoneClothRig const &rig = model.cloth;
    ClothPenetration result;
    size_t const colliders = d_capsules.size();
    if (d_world.size() != rig.size() or rig.clearance().size() != rig.size() * colliders)
        return result;
    for (size_t point = 0; point != d_world.size(); ++point)
        for (size_t idx = 0; idx != colliders; ++idx)
        {
            Capsule const &capsule = d_capsules[idx];
            float const depth = capsule.radius * rig.clearance()[point * colliders + idx] -
                glm::distance(d_world[point], closestPoint(capsule, d_world[point]));
            if (depth <= 0.005f)
                continue;
            ++result.points;
            result.deepest = std::max(result.deepest, depth);
            break;
        }
    return result;
}

} // namespace grphx
