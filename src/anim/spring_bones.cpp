#include "anim/spring_bones.hpp"

#include "anim/body_colliders.hpp"

#include <glm/gtc/constants.hpp>
#include <glm/gtx/quaternion.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <vector>

namespace grphx
{

namespace
{

constexpr float kSpringStep = 1.0f / 60.0f;
constexpr float kMaxTailSpeed = 6.0f; // m/s: no chain may pump itself faster than this

NodePose splitTransform(glm::mat4 const &matrix)
{
    NodePose pose;
    pose.translation = glm::vec3(matrix[3]);
    glm::mat3 basis(matrix);
    for (glm::length_t axis = 0; axis < 3; ++axis)
    {
        pose.scale[axis] = glm::length(basis[axis]);
        basis[axis] /= pose.scale[axis];
    }
    pose.rotation = glm::normalize(glm::quat_cast(basis));
    return pose;
}

glm::vec3 transformPoint(glm::mat4 const &matrix, glm::vec3 point)
{
    glm::vec3 const transformed(matrix * glm::vec4(point, 1.0f));
    return transformed;
}

glm::vec3 directionOr(glm::vec3 delta, glm::vec3 fallback)
{
    float const squared = glm::dot(delta, delta);
    return squared > 1e-10f ? delta / std::sqrt(squared) : fallback;
}

// Constrains the tail to the ground plane without changing the length of the joint.
glm::vec3 aboveGround(glm::vec3 tip, glm::vec3 root, glm::vec3 rest, float length, float groundY)
{
    if (tip.y >= groundY)
        return tip;
    float const rise = std::clamp(groundY - root.y, -length, length);
    glm::vec3 const flat = directionOr(
        glm::vec3(tip.x - root.x, 0.0f, tip.z - root.z),
        directionOr(glm::vec3(rest.x, 0.0f, rest.z), glm::vec3(1.0f, 0.0f, 0.0f)));
    float const reach = std::sqrt(std::max(0.0f, length * length - rise * rise));
    return root + reach * flat + glm::vec3(0.0f, rise, 0.0f);
}

// A fast turn can drag a free tail behind its attachment. Limit flips around that attachment.
glm::vec3 limitBend(glm::vec3 direction, glm::vec3 rest, float cosLimit)
{
    float const cosine = glm::dot(direction, rest);
    if (cosine >= cosLimit)
        return direction;
    glm::vec3 const tangent = direction - rest * cosine;
    float const length = glm::length(tangent);
    float const sinLimit = std::sqrt(1.0f - cosLimit * cosLimit);
    return length > 1e-5f ? rest * cosLimit + tangent * (sinLimit / length) : rest;
}

constexpr std::array<float, 3> kCollisionSamples{1.0f, 0.75f, 0.5f};
constexpr float kHairDepenetrationSpeed = 1.0f; // m/s: the fastest a collider pushes hair aside

glm::vec3 resolveCollisions(
    glm::vec3 tip,
    glm::vec3 root,
    glm::vec3 rest,
    float length,
    float radius,
    SpringChain const &chain,
    size_t jointIndex,
    std::vector<Capsule> const &colliders,
    float maxShift)
{
    glm::vec3 const free = tip;
    size_t const count = chain.colliders.size();
    bool const calibrated =
        chain.restClearance.size() == chain.joints.size() * count * kCollisionSamples.size();
    for (size_t iteration = 0; iteration < 3; ++iteration)
    {
        bool corrected = false;
        for (size_t collider = 0; collider < count; ++collider)
        {
            Capsule const &capsule = colliders[chain.colliders[collider]];
            // Every sample lies on the same segment, inside this sphere about its root.
            glm::vec3 const gap = root - closestPoint(capsule, root);
            float const reach = length + capsule.radius + radius;
            if (glm::dot(gap, gap) >= reach * reach)
                continue;
            // Garments test the tail only, as the VRM spec does and their colliders are tuned for.
            // Hair also tests along the bone, so strands can't slip between colliders.
            size_t const samples = chain.hair ? kCollisionSamples.size() : 1;
            for (size_t sample = 0; sample < samples; ++sample)
            {
                float const along = kCollisionSamples[sample];
                // Only push beyond the overlap the garment already has in its rest pose.
                float const allowance = calibrated
                    ? chain.restClearance
                          [(jointIndex * count + collider) * kCollisionSamples.size() + sample]
                    : 1.0f;
                glm::vec3 const point = glm::mix(root, tip, along);
                glm::vec3 const center = closestPoint(capsule, point);
                glm::vec3 const delta = point - center;
                float const distance = glm::length(delta);
                // A strand can be rooted inside its authored scalp collider. Allow the same
                // overlap at interior samples as in the animated pose near that attachment.
                glm::vec3 const initial = root + rest * (length * along);
                float const authoredDistance =
                    glm::length(initial - closestPoint(capsule, initial));
                float const contact = (capsule.radius + radius) * allowance;
                // Fades in with the root's depth: a switch would snap the strand as the root
                // crosses the surface.
                float const depth =
                    capsule.radius - glm::length(root - closestPoint(capsule, root));
                float const embedded = glm::smoothstep(0.0f, 0.5f * capsule.radius, depth);
                float const separation =
                    glm::mix(contact, std::min(contact, authoredDistance), embedded);
                if (distance + 1e-5f >= separation)
                    continue;
                glm::vec3 const outward = directionOr(delta, directionOr(initial - center, rest));
                tip += outward * ((separation - distance) / along);
                tip =
                    root + limitBend(directionOr(tip - root, rest), rest, chain.bendLimit) * length;
                corrected = true;
            }
        }
        if (not corrected)
            break;
    }
    // A fast arm would push a strand it sweeps through out in one step, a visible snap. Like a
    // physics engine's depenetration speed limit, the push is spread over a few steps instead.
    glm::vec3 const shift = tip - free;
    float const amount = glm::length(shift);
    if (amount > maxShift)
        tip = root + directionOr(free + shift * (maxShift / amount) - root, rest) * length;
    return tip;
}

// Natural frequencies (Hz) and travel limits (metres) per axis: lateral, vertical, forward.
struct TissueResponse
{
    glm::vec3 frequency;
    float     damping; // fraction of critical damping
    glm::vec3 limit;
};

// Upper body, realistic: about 4-5 cm vertical travel while running, as motion capture studies
// measure, with less side-to-side and little forward motion. Its vertical frequency sits
// above the running step rate (about 3 Hz), so it doesn't resonate with the stride. Stylized sits
// well below it: about twice the travel, and a lightly damped wobble that carries on after stops.
constexpr TissueResponse kRealisticTissue{{3.0f, 4.2f, 5.5f}, 0.35f, {0.03f, 0.04f, 0.02f}};
constexpr TissueResponse kStylizedTissue{{2.4f, 2.5f, 3.4f}, 0.18f, {0.06f, 0.075f, 0.035f}};
// Lower body: firm, fast tissue that ripples on footfalls by a centimetre or two.
constexpr TissueResponse kRealisticBody{{6.0f, 6.5f, 8.0f}, 0.3f, {0.01f, 0.012f, 0.006f}};
constexpr TissueResponse kStylizedBody{{3.5f, 4.0f, 5.0f}, 0.16f, {0.02f, 0.03f, 0.015f}};

// Advances the mass behind a soft-tissue chain and returns how far its chain swings about `root`.
glm::quat swingTissue(
    TissueMass &mass,
    glm::vec3 root,
    glm::vec3 axis,
    glm::vec3 up,
    float lever,
    float scale,
    TissueResponse const &response)
{
    glm::vec3 const anchor = root + axis * lever;
    glm::vec3 const step = mass.valid ? anchor - mass.anchor : glm::vec3(0.0f);
    glm::vec3 acceleration = (step - mass.anchorStep) / (kSpringStep * kSpringStep);
    // The torso rarely exceeds a few g; harder jolts come from animation and ground contact.
    float const maxAcceleration = 40.0f * scale;
    float const magnitude = glm::length(acceleration);
    if (magnitude > maxAcceleration)
        acceleration *= maxAcceleration / magnitude;
    if (not mass.valid)
        mass = {};
    mass.anchor = anchor;
    mass.anchorStep = step;
    mass.valid = true;

    glm::vec3 const vertical = directionOr(up - axis * glm::dot(up, axis), up);
    glm::mat3 const frame(glm::cross(vertical, axis), vertical, axis); // columns: local axes
    glm::mat3 const toLocal = glm::transpose(frame);
    glm::vec3 const omega = glm::two_pi<float>() * response.frequency;
    glm::vec3 const limit = response.limit * scale;
    glm::vec3 offset = toLocal * mass.offset;
    glm::vec3 velocity = toLocal * mass.velocity;
    glm::vec3 const drive = -(toLocal * acceleration);
    constexpr size_t kSubsteps = 4;
    float const h = kSpringStep / static_cast<float>(kSubsteps);
    for (size_t substep = 0; substep < kSubsteps; ++substep)
    {
        velocity +=
            (drive - omega * omega * offset - 2.0f * response.damping * omega * velocity) * h;
        offset += velocity * h;
        // Tissue stops softly at the end of its travel: clamp to an ellipsoid, keep sliding.
        float const reach = glm::length(offset / limit);
        if (reach > 1.0f)
        {
            offset /= reach;
            glm::vec3 const normal = glm::normalize(offset / (limit * limit));
            velocity -= normal * std::max(glm::dot(velocity, normal), 0.0f);
        }
    }
    mass.offset = frame * offset;
    mass.velocity = frame * velocity;
    glm::vec3 const swung = axis * lever + frame[0] * offset.x + frame[1] * offset.y;
    return glm::rotation(axis, glm::normalize(swung));
}

// How far the bone a spring chain hangs from is tipped from upright: the turn that would stand it
// up again, without a twist about the vertical, and the point it turns about.
struct Tilt
{
    glm::quat turn{1.0f, 0.0f, 0.0f, 0.0f};
    glm::vec3 pivot{0.0f};
};

Tilt tiltOf(
    SkinnedModel const &model,
    std::vector<glm::mat4> const &animated,
    glm::mat4 const &toWorld,
    glm::vec3 up,
    int node)
{
    if (node < 0)
        return {};
    glm::mat3 rest(1.0f);
    for (int bone = node; bone >= 0; bone = model.parents[static_cast<size_t>(bone)])
        rest = glm::mat3(nodeMatrix(model.restPose[static_cast<size_t>(bone)])) * rest;
    glm::vec3 const restUp = glm::inverse(rest) * glm::vec3(0.0f, 1.0f, 0.0f); // in the bone
    glm::mat4 const now = toWorld * animated[static_cast<size_t>(node)];
    glm::vec3 const boneUp = directionOr(glm::mat3(now) * restUp, up);
    return {glm::rotation(boneUp, up), glm::vec3(now[3])};
}

} // namespace

void measureRestClearance(SkinnedModel &model)
{
    std::vector<glm::mat4> rest;
    computeNodeTransforms(model, model.restPose, rest);
    // Legs keep their full colliders: garments are modelled around legs that stand together,
    // and a leg that steps out must still push them aside.
    std::vector<bool> onLeg(model.restPose.size(), false);
    for (char const *bone :
         {"leftUpperLeg",
          "rightUpperLeg",
          "leftLowerLeg",
          "rightLowerLeg",
          "leftFoot",
          "rightFoot"})
        if (auto const found = model.humanBones.find(bone); found != model.humanBones.end())
            onLeg[static_cast<size_t>(found->second)] = true;
    for (int const node : model.order) // parents come first
    {
        int const parent = model.parents[static_cast<size_t>(node)];
        if (parent >= 0 and onLeg[static_cast<size_t>(parent)])
            onLeg[static_cast<size_t>(node)] = true;
    }
    std::vector<Capsule> colliders;
    colliders.reserve(model.vrm.colliders.size());
    for (SpringCollider const &collider : model.vrm.colliders)
    {
        glm::mat4 const &matrix = rest[static_cast<size_t>(collider.node)];
        colliders.push_back(
            {transformPoint(matrix, collider.offset),
             transformPoint(matrix, collider.tail),
             collider.radius * maxScale(matrix)});
    }
    for (SpringChain &chain : model.vrm.springs)
    {
        chain.restClearance.clear();
        for (SpringJoint const &joint : chain.joints)
        {
            glm::mat4 const &matrix = rest[static_cast<size_t>(joint.node)];
            glm::vec3 const root(matrix[3]);
            glm::vec3 const tip = transformPoint(matrix, joint.tail);
            float const radius = joint.radius * maxScale(matrix);
            for (size_t const index : chain.colliders)
            {
                Capsule const &capsule = colliders[index];
                float const contact = capsule.radius + radius;
                bool const leg = onLeg[static_cast<size_t>(model.vrm.colliders[index].node)];
                for (float const along : kCollisionSamples)
                {
                    if (leg)
                    {
                        chain.restClearance.push_back(1.0f);
                        continue;
                    }
                    glm::vec3 const point = glm::mix(root, tip, along);
                    float const distance = glm::length(point - closestPoint(capsule, point));
                    chain.restClearance.push_back(
                        contact > 1e-6f ? std::min(distance / contact, 1.0f) : 1.0f);
                }
            }
        }
    }
}

void SpringBones::reset()
{
    d_tails.clear();
    d_masses.clear();
    d_remainder = 0.0f;
    d_lastPose.clear();
}

void SpringBones::update(
    Pose &pose,
    SkinnedModel const &model,
    glm::mat4 const &toWorld,
    float dt,
    SecondaryMotionStrength const &strength,
    GarmentMotion garments)
{
    if (model.vrm.springs.empty() or dt <= 0.0f)
        return;
    if (garments != d_garments)
        reset(); // the garment chains start over from the animation
    d_garments = garments;
    if (dt > 0.1f)
        reset(); // A suspended frame is a discontinuity, like switching characters.

    if (d_lastPose.empty())
    {
        d_lastPose = pose;
        d_lastWorld = toWorld;
        d_lastOrigin = glm::vec3(toWorld[3]);
        d_airVelocity = glm::vec3(0.0f);
        d_previousDelta.assign(pose.size(), glm::quat(1, 0, 0, 0));
        d_currentDelta = d_previousDelta;
        dt = std::min(dt, kSpringStep);
    }

    d_remainder += dt;
    while (d_remainder >= kSpringStep)
    {
        d_remainder -= kSpringStep;
        float const t = std::clamp(1.0f - d_remainder / dt, 0.0f, 1.0f);
        Pose sample;
        blendPoses(d_lastPose, pose, t, sample);
        NodePose const from = splitTransform(d_lastWorld);
        NodePose const to = splitTransform(toWorld);
        NodePose const frame{
            glm::mix(from.translation, to.translation, t),
            glm::slerp(from.rotation, to.rotation, t),
            glm::mix(from.scale, to.scale, t)};
        d_previousDelta.swap(d_currentDelta);
        simulate(sample, model, nodeMatrix(frame), strength);
    }
    d_lastPose = pose;
    d_lastWorld = toWorld;
    float const fraction = d_remainder / kSpringStep;
    for (size_t chain = 0; chain != model.vrm.springs.size(); ++chain)
    {
        if (not drives(model, chain))
            continue;
        for (SpringJoint const &joint : model.vrm.springs[chain].joints)
        {
            auto const idx = static_cast<size_t>(joint.node);
            pose[idx].rotation = glm::normalize(
                glm::slerp(d_previousDelta[idx], d_currentDelta[idx], fraction) *
                pose[idx].rotation);
        }
    }
}

bool SpringBones::drives(SkinnedModel const &model, size_t chain) const
{
    switch (d_garments)
    {
        case GarmentMotion::Springs:
            return true;
        case GarmentMotion::BoneCloth:
            return not model.cloth.covers(chain);
        case GarmentMotion::MeshCloth:
            return not model.vrm.springs[chain].meshCloth;
    }
    return true;
}

void SpringBones::simulate(
    Pose const &base,
    SkinnedModel const &model,
    glm::mat4 const &toWorld,
    SecondaryMotionStrength const &strength)
{
    d_tails.resize(base.size());
    std::vector<glm::mat4> animated;
    computeNodeTransforms(model, base, animated);
    std::vector<Capsule> colliders;
    colliders.reserve(model.vrm.colliders.size());
    for (SpringCollider const &collider : model.vrm.colliders)
    {
        glm::mat4 const matrix = toWorld * animated[static_cast<size_t>(collider.node)];
        colliders.push_back(
            {transformPoint(matrix, collider.offset),
             transformPoint(matrix, collider.tail),
             collider.radius * maxScale(matrix)});
    }

    struct DrivenJoint
    {
        SpringJoint const *joint = nullptr;
        SpringChain const *chain = nullptr;
        size_t             chainIndex = 0;
        size_t             jointIndex = 0;
        float              lengthFromRoot = 0.0f;
        float              freedom = 0.0f; // share of the tilt the joint hangs by (see below)
    };
    std::vector<SpringChain> const &springs = model.vrm.springs;
    std::vector<DrivenJoint> driven(base.size());
    for (size_t chainIndex = 0; chainIndex < springs.size(); ++chainIndex)
    {
        if (not drives(model, chainIndex))
            continue;
        for (size_t jointIndex = 0; jointIndex < springs[chainIndex].joints.size(); ++jointIndex)
        {
            SpringJoint const &joint = springs[chainIndex].joints[jointIndex];
            driven[static_cast<size_t>(joint.node)] = {
                &joint, &springs[chainIndex], chainIndex, jointIndex};
        }
    }

    float const scale = maxScale(toWorld);
    // The model's root may be offset from the soles by its fit-to-height transform.
    float const groundY = (toWorld * glm::inverse(model.rootFix)[3]).y + 0.005f;
    float const maxHairShift = kHairDepenetrationSpeed * kSpringStep * scale;
    d_masses.resize(springs.size());
    TissueResponse const &upperResponse =
        strength.stylizedTissue ? kStylizedTissue : kRealisticTissue;
    TissueResponse const &lowerResponse = strength.stylizedTissue ? kStylizedBody : kRealisticBody;
    glm::vec3 const up = directionOr(glm::vec3(toWorld[1]), {0, 1, 0});
    std::vector<glm::quat> swings(springs.size(), glm::quat(1, 0, 0, 0));
    glm::vec3 const origin(toWorld[3]);
    glm::vec3 const travel = origin - d_lastOrigin;
    d_lastOrigin = origin;
    d_airVelocity =
        glm::mix(d_airVelocity, -travel / kSpringStep, 1.0f - std::exp(-9.0f * kSpringStep));
    float const airSpeed = glm::length(d_airVelocity);
    glm::vec3 const airflow = d_airVelocity / std::max(airSpeed, 0.001f);
    // Hair and garments are styled on an upright body. Tipped, the free ends of a chain hang as
    // they would there, while its roots keep to the bone it hangs from.
    std::vector<Tilt> tilts(springs.size());
    for (size_t chainIndex = 0; chainIndex < springs.size(); ++chainIndex)
        if (not springs[chainIndex].joints.empty())
            tilts[chainIndex] = tiltOf(
                model,
                animated,
                toWorld,
                up,
                model.parents[static_cast<size_t>(springs[chainIndex].joints.front().node)]);
    std::vector<glm::mat4> world(base.size());
    for (int const node : model.order)
    {
        auto const idx = static_cast<size_t>(node);
        int const parent = model.parents[idx];
        glm::mat4 const &parentWorld = parent >= 0 ? world[static_cast<size_t>(parent)] : toWorld;
        glm::mat4 const jointWorld = parentWorld * nodeMatrix(base[idx]);
        world[idx] = jointWorld;
        DrivenJoint &entry = driven[idx];
        if (not entry.joint)
            continue;
        SpringJoint const &joint = *entry.joint;
        SpringChain const &chain = *entry.chain;
        glm::vec3 const root(jointWorld[3]);
        glm::vec3 const restTail = transformPoint(jointWorld, joint.tail);
        float const length = glm::length(restTail - root);
        if (length <= 1e-5f)
            continue;
        glm::vec3 const rest = (restTail - root) / length;
        glm::vec3 tip(0.0f);
        glm::vec3 hanging = rest; // where the spring pulls the tail
        float const maxShift = chain.hair ? maxHairShift : std::numeric_limits<float>::max();
        if ((chain.upperBody or chain.tissue) and chain.depth > 0.0f)
        {
            // Tissue swings mostly at its base; each joint further out adds half as much.
            if (entry.jointIndex == 0)
                swings[entry.chainIndex] = swingTissue(
                    d_masses[entry.chainIndex],
                    root,
                    rest,
                    up,
                    0.5f * chain.depth * scale,
                    scale,
                    chain.upperBody ? upperResponse : lowerResponse);
            float const share = std::pow(0.5f, static_cast<float>(entry.jointIndex)) * 0.5f /
                (1.0f - std::pow(0.5f, static_cast<float>(chain.joints.size())));
            tip = root +
                glm::slerp(glm::quat(1, 0, 0, 0), swings[entry.chainIndex], share) *
                    (restTail - root);
        }
        else
        {
            glm::mat4 const center = chain.center >= 0
                ? toWorld * animated[static_cast<size_t>(chain.center)]
                : glm::mat4(1.0f);
            // Loose attachments travel with the avatar while retaining local motion and turn
            // inertia.
            glm::mat4 reference = center;
            if (chain.center < 0)
                reference[3] = glm::vec4(glm::vec3(toWorld[3]) * 0.9f, 1.0f);
            glm::mat4 const inverseCenter = glm::inverse(reference);
            Tail &state = d_tails[idx];
            if (not state.valid)
            {
                glm::vec3 const initial = transformPoint(inverseCenter, restTail);
                state = {.previous = initial, .current = initial, .valid = true};
            }
            glm::vec3 const current = transformPoint(reference, state.current);
            glm::vec3 const previous = transformPoint(reference, state.previous);
            DrivenJoint const *const parentJoint =
                parent >= 0 and driven[static_cast<size_t>(parent)].chain == &chain
                ? &driven[static_cast<size_t>(parent)]
                : nullptr;
            entry.lengthFromRoot = length + (parentJoint ? parentJoint->lengthFromRoot : 0.0f);
            // Hair is styled at its roots; cloth drapes from where it is sewn on.
            entry.freedom = chain.hair ? glm::smoothstep(0.05f, 0.60f, entry.lengthFromRoot) : 1.0f;
            float const freedom = entry.freedom;
            Tilt const &tilt = tilts[entry.chainIndex];
            glm::quat const identity(1.0f, 0.0f, 0.0f, 0.0f);
            glm::quat const hang = glm::slerp(identity, tilt.turn, freedom);
            // The rest direction follows the simulated parent, which already hangs by its share.
            hanging =
                glm::slerp(
                    identity, tilt.turn, freedom - (parentJoint ? parentJoint->freedom : 0.0f)) *
                rest;
            float const drag = 1.0f - joint.drag;
            // VRM stiffness and gravity are per-second positional terms applied to the tail.
            tip = current + (current - previous) * drag +
                (hanging * joint.stiffness + joint.gravity) * (kSpringStep * scale);
            tip = root +
                limitBend(directionOr(tip - root, hanging), hanging, chain.bendLimit) * length;
            if (chain.hair)
            {
                // Local bend limits alone accumulate down a long lock. Constrain its distance
                // from the animated hairstyle, with progressively more freedom toward the end.
                glm::vec3 const styled = transformPoint(toWorld * animated[idx], joint.tail);
                glm::vec3 const guide = tilt.pivot + hang * (styled - tilt.pivot);
                // Air resistance acts across the lock. Long free ends trail the head, while short
                // bangs and roots keep their shape. The load dies away as the character slows.
                glm::vec3 const transverse = airflow - hanging * glm::dot(airflow, hanging);
                float const pressure = airSpeed * airSpeed / (36.0f + airSpeed * airSpeed);
                tip += transverse * (joint.stiffness * scale * kSpringStep * freedom * pressure);
                glm::vec3 const offset = tip - guide;
                float const radius = (0.18f + 0.25f * freedom) * entry.lengthFromRoot;
                float const distance = glm::length(offset);
                if (distance > radius)
                    tip = guide + offset * (radius / distance);
                tip = root + directionOr(tip - root, hanging) * length;
            }
            tip = resolveCollisions(
                tip,
                root,
                hanging,
                length,
                joint.radius * maxScale(jointWorld),
                chain,
                entry.jointIndex,
                colliders,
                maxShift);

            if (not chain.upperBody and not chain.tissue)
                tip = aboveGround(tip, root, hanging, length, groundY);
            // A tail pushed by a collider or pulled by its guide can gain speed every step until
            // it balloons: cap how far it may travel in one step.
            glm::vec3 const step = tip - current;
            float const maxTravel = kMaxTailSpeed * kSpringStep * scale;
            if (float const distance = glm::length(step); distance > maxTravel)
                tip = current + step * (maxTravel / distance);
            state.previous = state.current;
            state.current = transformPoint(inverseCenter, tip);
        }
        float gain = strength.other;
        if (chain.upperBody)
            gain = strength.upperBody;
        else if (chain.tissue)
            gain = strength.lowerBody;
        else if (chain.hair)
            gain = strength.hair;
        if (gain != 1.0f)
        {
            glm::vec3 const direction = directionOr(tip - root, hanging);
            float const angle = glm::angle(glm::rotation(hanging, direction));
            if (angle > 1e-5f)
            {
                float const weight = std::min(gain, 1.307f / angle);
                glm::quat const rotation =
                    glm::slerp(glm::quat(1, 0, 0, 0), glm::rotation(hanging, direction), weight);
                tip = root + (rotation * hanging) * length;
                if (gain > 0.0f)
                    tip = resolveCollisions(
                        tip,
                        root,
                        hanging,
                        length,
                        joint.radius * maxScale(jointWorld),
                        chain,
                        entry.jointIndex,
                        colliders,
                        maxShift);
            }
            if (gain == 0.0f)
                tip = restTail;
        }
        if (not chain.upperBody and not chain.tissue and gain > 0.0f and gain != 1.0f)
            tip = aboveGround(tip, root, hanging, length, groundY);
        glm::mat3 const inverseParent = glm::inverse(glm::mat3(parentWorld));
        glm::vec3 const from = glm::normalize(inverseParent * rest);
        glm::vec3 const to = glm::normalize(inverseParent * (tip - root));
        d_currentDelta[idx] = glm::rotation(from, to);
        NodePose simulated = base[idx];
        simulated.rotation = glm::normalize(d_currentDelta[idx] * base[idx].rotation);
        world[idx] = parentWorld * nodeMatrix(simulated);
    }
}

} // namespace grphx
