#include "anim/mannequin.hpp"

#include "anim/retarget.hpp"
#include "core/log.hpp"
#include "core/paths.hpp"

#include <glm/gtc/constants.hpp>
#include <glm/gtx/quaternion.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <expected>
#include <filesystem>
#include <format>
#include <functional>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

namespace grphx
{

namespace
{

enum class Bone : uint32_t
{
    Pelvis,
    Chest,
    Head,
    ShoulderL,
    UpperArmL,
    LowerArmL,
    HandL,
    ShoulderR,
    UpperArmR,
    LowerArmR,
    HandR,
    ThighL,
    ShinL,
    ThighR,
    ShinR,
    FootL,
    FootR,
    Count,
};

constexpr size_t kBoneCount = static_cast<size_t>(Bone::Count);

constexpr size_t index(Bone bone)
{
    return static_cast<size_t>(bone);
}

constexpr glm::vec3 kBody{0.90f, 0.90f, 0.93f};
constexpr glm::vec3 kAccent{0.32f, 0.35f, 0.44f};
constexpr glm::vec3 kVisor{0.12f, 0.14f, 0.20f};

// Appends a smooth capsule from a to b (a sphere when a == b), rigidly attached to `bone`.
void addCapsule(
    gfx::MeshData &mesh, glm::vec3 a, glm::vec3 b, float radius, glm::vec3 color, Bone bone)
{
    constexpr size_t kSegments = 18;
    constexpr size_t kRingsPerCap = 6;

    float const length = glm::length(b - a);
    glm::vec3 const axis = length > 1e-5f ? (b - a) / length : glm::vec3(0, 1, 0);
    glm::vec3 const helper = std::abs(axis.y) < 0.99f ? glm::vec3(0, 1, 0) : glm::vec3(1, 0, 0);
    glm::vec3 const side = glm::normalize(glm::cross(helper, axis));
    glm::vec3 const up = glm::cross(axis, side);

    auto const joint = static_cast<uint32_t>(bone);
    auto const base = static_cast<uint32_t>(mesh.skinnedVertices.size());

    // Rings from the pole at `a` to the pole at `b`: one hemisphere around each end point.
    size_t const ringCount = 2 * (kRingsPerCap + 1);
    for (size_t ring = 0; ring != ringCount; ++ring)
    {
        bool const upperCap = ring > kRingsPerCap;
        size_t const step = upperCap ? ring - kRingsPerCap - 1 : ring;
        float const theta = glm::half_pi<float>() *
            (static_cast<float>(step) / kRingsPerCap - (upperCap ? 0.0f : 1.0f));
        glm::vec3 const center = upperCap ? b : a;

        for (size_t segment = 0; segment <= kSegments; ++segment)
        {
            float const phi = glm::two_pi<float>() * static_cast<float>(segment) / kSegments;
            glm::vec3 const radial = side * std::cos(phi) + up * std::sin(phi);
            glm::vec3 const normal = axis * std::sin(theta) + radial * std::cos(theta);
            mesh.skinnedVertices.push_back(
                {glm::vec4(center + normal * radius, 1.0f),
                 glm::vec4(normal, 0.0f),
                 glm::vec4(color, 1.0f),
                 glm::uvec4(joint, 0, 0, 0),
                 glm::vec4(1.0f, 0.0f, 0.0f, 0.0f),
                 glm::vec4(0.0f)});
        }
    }

    uint32_t const stride = kSegments + 1;
    for (uint32_t ring = 0; ring + 1 < ringCount; ++ring)
    {
        for (uint32_t segment = 0; segment != kSegments; ++segment)
        {
            uint32_t const corner = base + ring * stride + segment;
            mesh.indices.insert(
                mesh.indices.end(),
                {corner,
                 corner + stride,
                 corner + 1,
                 corner + 1,
                 corner + stride,
                 corner + stride + 1});
        }
    }
}

void buildSkeleton(SkinnedModel &model)
{
    struct BoneSetup
    {
        Bone      bone;
        Bone      parent;
        glm::vec3 offset; // from the parent's origin, in the rest pose
    };
    BoneSetup const bones[] = {
        {Bone::Pelvis, Bone::Count, {0.0f, 0.98f, 0.0f}},
        {Bone::Chest, Bone::Pelvis, {0.0f, 0.10f, 0.0f}},
        {Bone::Head, Bone::Chest, {0.0f, 0.42f, 0.0f}},
        {Bone::ShoulderL, Bone::Chest, {0.08f, 0.36f, 0.0f}},
        {Bone::UpperArmL, Bone::ShoulderL, {0.13f, 0.0f, 0.0f}},
        {Bone::LowerArmL, Bone::UpperArmL, {0.0f, -0.29f, 0.0f}},
        {Bone::HandL, Bone::LowerArmL, {0.0f, -0.31f, 0.0f}},
        {Bone::ShoulderR, Bone::Chest, {-0.08f, 0.36f, 0.0f}},
        {Bone::UpperArmR, Bone::ShoulderR, {-0.13f, 0.0f, 0.0f}},
        {Bone::LowerArmR, Bone::UpperArmR, {0.0f, -0.29f, 0.0f}},
        {Bone::HandR, Bone::LowerArmR, {0.0f, -0.31f, 0.0f}},
        {Bone::ThighL, Bone::Pelvis, {0.10f, -0.06f, 0.0f}},
        {Bone::ShinL, Bone::ThighL, {0.0f, -0.44f, 0.0f}},
        {Bone::ThighR, Bone::Pelvis, {-0.10f, -0.06f, 0.0f}},
        {Bone::ShinR, Bone::ThighR, {0.0f, -0.44f, 0.0f}},
        {Bone::FootL, Bone::ShinL, {0.0f, -0.43f, 0.0f}},
        {Bone::FootR, Bone::ShinR, {0.0f, -0.43f, 0.0f}},
    };

    model.humanBones = {
        {"hips", static_cast<int>(Bone::Pelvis)},
        {"spine", static_cast<int>(Bone::Chest)},
        {"head", static_cast<int>(Bone::Head)},
        {"leftShoulder", static_cast<int>(Bone::ShoulderL)},
        {"leftUpperArm", static_cast<int>(Bone::UpperArmL)},
        {"leftLowerArm", static_cast<int>(Bone::LowerArmL)},
        {"leftHand", static_cast<int>(Bone::HandL)},
        {"rightShoulder", static_cast<int>(Bone::ShoulderR)},
        {"rightUpperArm", static_cast<int>(Bone::UpperArmR)},
        {"rightLowerArm", static_cast<int>(Bone::LowerArmR)},
        {"rightHand", static_cast<int>(Bone::HandR)},
        {"leftUpperLeg", static_cast<int>(Bone::ThighL)},
        {"leftLowerLeg", static_cast<int>(Bone::ShinL)},
        {"rightUpperLeg", static_cast<int>(Bone::ThighR)},
        {"rightLowerLeg", static_cast<int>(Bone::ShinR)},
        {"leftFoot", static_cast<int>(Bone::FootL)},
        {"rightFoot", static_cast<int>(Bone::FootR)},
    };
    model.parents.resize(kBoneCount);
    model.restPose.resize(kBoneCount);
    for (BoneSetup const &setup : bones)
    {
        size_t const bone = index(setup.bone);
        model.parents[bone] = setup.parent == Bone::Count ? -1 : static_cast<int>(setup.parent);
        model.restPose[bone].translation = setup.offset;
        model.order.push_back(static_cast<int>(bone)); // listed parents first
        model.palette.push_back({static_cast<int>(bone), glm::mat4(1.0f)});
    }
}

void buildBody(gfx::MeshData &mesh)
{
    addCapsule(mesh, {-0.09f, 0.0f, 0.0f}, {0.09f, 0.0f, 0.0f}, 0.11f, kBody, Bone::Pelvis);

    addCapsule(mesh, {0.0f, 0.02f, 0.0f}, {0.0f, 0.20f, 0.0f}, 0.12f, kBody, Bone::Chest);
    addCapsule(mesh, {-0.09f, 0.30f, 0.0f}, {0.09f, 0.30f, 0.0f}, 0.14f, kBody, Bone::Chest);

    addCapsule(mesh, {0.0f, 0.0f, 0.0f}, {0.0f, 0.08f, 0.0f}, 0.05f, kBody, Bone::Head);
    addCapsule(mesh, {0.0f, 0.14f, 0.0f}, {0.0f, 0.14f, 0.0f}, 0.13f, kBody, Bone::Head);
    addCapsule(mesh, {-0.055f, 0.15f, 0.105f}, {0.055f, 0.15f, 0.105f}, 0.035f, kVisor, Bone::Head);

    for (auto const &[upper, lower] :
         {std::pair{Bone::UpperArmL, Bone::LowerArmL}, std::pair{Bone::UpperArmR, Bone::LowerArmR}})
    {
        addCapsule(mesh, {0.0f, 0.0f, 0.0f}, {0.0f, -0.27f, 0.0f}, 0.055f, kBody, upper);
        addCapsule(mesh, {0.0f, 0.0f, 0.0f}, {0.0f, -0.25f, 0.0f}, 0.045f, kBody, lower);
    }
    for (Bone const hand : {Bone::HandL, Bone::HandR})
        addCapsule(mesh, {0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}, 0.055f, kAccent, hand);

    for (auto const &[thigh, shin] :
         {std::pair{Bone::ThighL, Bone::ShinL}, std::pair{Bone::ThighR, Bone::ShinR}})
    {
        addCapsule(mesh, {0.0f, 0.0f, 0.0f}, {0.0f, -0.42f, 0.0f}, 0.08f, kBody, thigh);
        addCapsule(mesh, {0.0f, 0.0f, 0.0f}, {0.0f, -0.40f, 0.0f}, 0.06f, kBody, shin);
    }
    for (Bone const foot : {Bone::FootL, Bone::FootR})
        addCapsule(mesh, {0.0f, 0.0f, 0.03f}, {0.0f, 0.0f, 0.13f}, 0.045f, kAccent, foot);
}

// --- Procedural animation ---
// Signs, for a figure facing +Z: rotX(+) swings a hanging limb backwards and bends a knee; rotX(-)
// swings it forwards and bends an elbow; rotZ(+) moves the left arm outwards (rotZ(-) the right).

glm::quat rotX(float radians)
{
    return glm::angleAxis(radians, glm::vec3(1, 0, 0));
}

glm::quat rotY(float radians)
{
    return glm::angleAxis(radians, glm::vec3(0, 1, 0));
}

glm::quat rotZ(float radians)
{
    return glm::angleAxis(radians, glm::vec3(0, 0, 1));
}

void setRotation(Pose &pose, Bone bone, glm::quat rotation)
{
    pose[index(bone)].rotation = rotation;
}

// Gait parameters shared by walking and running.
struct Gait
{
    float legSwing;
    float kneeBase;
    float kneeBend;
    float armSwing;
    float elbowBend;
    float lean;
    float twist;
    float bob;
};

void swingArm(Pose &pose, Gait const &gait, bool left, float swing, float lag)
{
    float const side = left ? 1.0f : -1.0f;
    float const backswing = side * swing;
    // Open the elbow on the backswing. On the forward drive the hand tracks toward the chest.
    float const flexion = gait.elbowBend * (1.0f - 0.30f * side * lag);
    float const inward = gait.armSwing * 0.23f * (1.0f - backswing);
    setRotation(
        pose,
        left ? Bone::UpperArmL : Bone::UpperArmR,
        rotY(-side * inward) * rotZ(side * 0.075f) * rotX(gait.armSwing * (backswing + 0.14f)));
    setRotation(pose, left ? Bone::LowerArmL : Bone::LowerArmR, rotX(-flexion));
    setRotation(
        pose, left ? Bone::HandL : Bone::HandR, rotY(side * 0.09f) * rotX(-0.045f * side * lag));
}

void gaitPose(Gait const &gait, float phase, Pose &pose)
{
    float const angle = glm::two_pi<float>() * phase;
    float const swing = std::sin(angle);
    float const passing = std::cos(angle);
    // Both gaits use the same contact phase. The second harmonic shapes the stance travel.
    float const stride = swing - 0.12f * std::sin(2.0f * angle);
    float const oppositeStride = -swing - 0.12f * std::sin(2.0f * angle);
    setRotation(pose, Bone::ThighL, rotX(-gait.legSwing * stride));
    setRotation(pose, Bone::ThighR, rotX(-gait.legSwing * oppositeStride));
    float const leftRecovery = std::max(0.0f, passing);
    float const rightRecovery = std::max(0.0f, -passing);
    setRotation(pose, Bone::ShinL, rotX(gait.kneeBase + gait.kneeBend * leftRecovery));
    setRotation(pose, Bone::ShinR, rotX(gait.kneeBase + gait.kneeBend * rightRecovery));

    float const lag = std::sin(angle - 0.28f);
    swingArm(pose, gait, true, swing, lag);
    swingArm(pose, gait, false, swing, lag);
    setRotation(pose, Bone::ShoulderL, rotY(gait.twist * swing * 0.35f));
    setRotation(pose, Bone::ShoulderR, rotY(gait.twist * swing * 0.35f));
    setRotation(
        pose, Bone::Chest, rotX(gait.lean) * rotY(gait.twist * lag) * rotZ(0.035f * passing));
    setRotation(pose, Bone::Pelvis, rotY(-gait.twist * 0.8f * swing) * rotZ(-0.05f * passing));
    setRotation(pose, Bone::Head, rotX(-gait.lean * 0.6f) * rotY(-0.05f * lag));
    pose[index(Bone::Pelvis)].translation.y += gait.bob * std::cos(2.0f * angle) - gait.bob;
}

// Solve the shared leg for an ankle target and sole pitch in the sagittal plane.
void placeLeg(Pose &pose, Bone thigh, Bone shin, float forward, float down, float solePitch)
{
    constexpr float kFemur = 0.44f;
    constexpr float kTibia = 0.43f;
    float const knee = std::acos(
        std::clamp(
            (down * down + forward * forward - kFemur * kFemur - kTibia * kTibia) /
                (2.0f * kFemur * kTibia),
            -1.0f,
            1.0f));
    float const hip = -std::atan2(forward, down) -
        std::atan2(kTibia * std::sin(knee), kFemur + kTibia * std::cos(knee));
    setRotation(pose, thigh, rotX(hip));
    setRotation(pose, shin, rotX(knee));
    setRotation(
        pose, thigh == Bone::ThighL ? Bone::FootL : Bone::FootR, rotX(solePitch - hip - knee));
}

// A sagittal ankle path through touchdown, loading, toe-off and recovery. Each sample
// stores forward reach and clearance above the contact plane, in mannequin metres.
void runLeg(Pose &pose, Bone thigh, Bone shin, float phase, float hipOffset)
{
    static constexpr std::array<glm::vec2, 8> kAnkles{
        {{0.24f, 0.015f},
         {0.035f, 0.0f},
         {-0.20f, 0.015f},
         {-0.37f, 0.12f},
         {-0.32f, 0.32f},
         {-0.06f, 0.38f},
         {0.23f, 0.25f},
         {0.34f, 0.10f}}};
    float const cursor = (phase - std::floor(phase)) * kAnkles.size();
    auto const idx = static_cast<size_t>(cursor);
    auto point = [idx](size_t ahead) { return kAnkles[(idx + ahead) % kAnkles.size()]; };
    float const t = cursor - static_cast<float>(idx);
    glm::vec2 const p = glm::mix(point(0), point(1), glm::smoothstep(0.0f, 1.0f, t)) +
        0.5f * t * (1.0f - t) * ((1.0f - t) * (point(1) - point(7)) - t * (point(2) - point(0)));
    float const down = 0.87f + hipOffset - p.y;
    // Keep the sole level under load and roll onto the toe during push-off.
    float const toeOff =
        glm::smoothstep(1.0f, 3.0f, cursor) * (1.0f - glm::smoothstep(3.0f, 6.0f, cursor));
    placeLeg(pose, thigh, shin, p.x, down, 0.65f * toeOff);
}

void idlePose(float phase, Pose &pose)
{
    float const angle = glm::two_pi<float>() * phase;
    float const breath = std::sin(2.0f * angle);
    float const settle = std::sin(angle - 0.7f);
    // Stand mostly on the left leg. Keep the pelvis quiet so breathing doesn't lift both feet.
    pose[index(Bone::Pelvis)].translation.x += 0.026f;
    setRotation(pose, Bone::Pelvis, rotZ(0.026f));
    setRotation(pose, Bone::ThighL, rotZ(-0.056f) * rotX(-0.035f));
    setRotation(pose, Bone::ShinL, rotX(0.07f));
    setRotation(pose, Bone::ThighR, rotZ(-0.056f) * rotX(-0.15f));
    setRotation(pose, Bone::ShinR, rotX(0.21f));
    setRotation(
        pose, Bone::Chest, rotZ(-0.045f) * rotY(0.035f + 0.009f * settle) * rotX(0.012f * breath));
    setRotation(pose, Bone::Head, rotZ(0.018f) * rotY(-0.025f + 0.022f * settle));
    setRotation(pose, Bone::UpperArmL, rotZ(0.09f) * rotX(0.045f));
    setRotation(pose, Bone::UpperArmR, rotZ(-0.08f) * rotX(-0.03f));
    setRotation(pose, Bone::LowerArmL, rotX(-0.24f - 0.012f * breath));
    setRotation(pose, Bone::LowerArmR, rotX(-0.17f));
    setRotation(pose, Bone::HandL, rotY(0.16f) * rotZ(-0.04f));
    setRotation(pose, Bone::HandR, rotY(-0.12f) * rotZ(0.03f));
}

void jumpPose(float phase, Pose &pose)
{
    // Rise with a driving knee, tuck near the apex, then reach down to receive the landing.
    float const gather = glm::smoothstep(0.06f, 0.44f, phase);
    float const reach = glm::smoothstep(0.48f, 0.88f, phase);
    float const tuck = gather * (1.0f - reach);
    placeLeg(
        pose,
        Bone::ThighL,
        Bone::ShinL,
        0.13f + 0.12f * tuck,
        0.63f - 0.17f * tuck + 0.18f * reach,
        0.06f + 0.22f * tuck);
    placeLeg(
        pose,
        Bone::ThighR,
        Bone::ShinR,
        -0.22f + 0.20f * gather,
        0.80f - 0.19f * tuck,
        0.40f - 0.30f * reach);
    float const spread = 0.16f + 0.15f * reach;
    setRotation(pose, Bone::UpperArmL, rotZ(spread) * rotX(0.43f - 0.40f * gather));
    setRotation(pose, Bone::UpperArmR, rotZ(-spread) * rotX(-0.49f + 0.49f * gather));
    setRotation(pose, Bone::LowerArmL, rotX(-0.80f + 0.35f * reach));
    setRotation(pose, Bone::LowerArmR, rotX(-1.06f + 0.55f * reach));
    setRotation(pose, Bone::Chest, rotX(0.12f + 0.07f * tuck) * rotY(0.08f * (1.0f - reach)));
    setRotation(pose, Bone::Head, rotX(-0.09f));
}
// Points an arm, in the figure's frame (facing +Z, left +X, up +Y): the upper arm along `upper`,
// the elbow bent by `bend` radians towards `towards`. `parent` is the shoulder's rotation in that
// frame. Choosing the bend's direction keeps the forearm from folding across the body.
void aimArm(
    Pose &pose,
    Bone upperArm,
    Bone lowerArm,
    glm::quat parent,
    glm::vec3 upper,
    glm::vec3 towards,
    float bend)
{
    glm::quat const toLocal = glm::inverse(parent);
    glm::vec3 const along = glm::normalize(toLocal * upper);
    glm::vec3 const side = toLocal * towards;
    glm::vec3 const front = glm::normalize(side - along * glm::dot(side, along));
    // The rest arm hangs along -Y, and rotX(-) bends the elbow towards +Z.
    glm::vec3 const up = -along;
    setRotation(pose, upperArm, glm::quat_cast(glm::mat3(glm::cross(up, front), up, front)));
    setRotation(pose, lowerArm, rotX(-bend));
}

// Low and leaning back: the leading leg stretched forward, the other folded under.
void slidePose(float phase, Pose &pose)
{
    float const brace = 0.5f - 0.5f * std::cos(glm::two_pi<float>() * phase);
    pose[index(Bone::Pelvis)].translation.y -= 0.45f + 0.05f * brace;
    glm::quat const pelvis = rotY(0.12f + 0.10f * brace);
    setRotation(pose, Bone::Pelvis, pelvis);
    float const down = 0.87f - (0.45f + 0.05f * brace);
    placeLeg(pose, Bone::ThighL, Bone::ShinL, 0.59f + 0.13f * brace, down, -0.10f);
    placeLeg(pose, Bone::ThighR, Bone::ShinR, -0.12f - 0.08f * brace, down - 0.045f, 0.48f);
    glm::quat const chest = rotY(-0.12f) * rotX(-0.30f - 0.15f * brace);
    setRotation(pose, Bone::Chest, chest);
    setRotation(pose, Bone::Head, rotX(0.35f));
    // Let the trailing hand hang beside the hip with a soft elbow. The leading elbow stays low
    // and bends a little more as the player braces, with the wrist relaxed.
    aimArm(
        pose,
        Bone::UpperArmL,
        Bone::LowerArmL,
        pelvis * chest,
        {0.45f + 0.05f * brace, -1.0f, -0.25f},
        {0.0f, 0.0f, 1.0f},
        0.27f - 0.06f * brace);
    aimArm(
        pose,
        Bone::UpperArmR,
        Bone::LowerArmR,
        pelvis * chest,
        {-0.58f, -0.58f - 0.10f * brace, 0.48f},
        {0.22f, 0.12f, 1.0f},
        0.95f + 0.10f * brace);
    setRotation(pose, Bone::HandR, rotX(0.10f));
}

// The moonwalk's numbers, in mannequin metres: a cycle is two steps.
constexpr float kMoonwalkCycle = 1.1f;  // seconds
constexpr float kMoonwalkReach = 0.15f; // each foot travels this far either side of its hip
constexpr float kMoonwalkSpeed = 4.0f * kMoonwalkReach / kMoonwalkCycle; // the body's glide

// One foot of the moonwalk: half the cycle flat, sliding back under the body; the other half
// on its toes, the ball planted while the body glides back over it (so, relative to the hips,
// moving forward at the glide speed). The heel pops up and drops quickly at the switches.
void moonwalkLeg(Pose &pose, Bone thigh, Bone shin, float phase, float hipDrop)
{
    constexpr float kFoot = 0.14f; // ankle to ball
    float const cycle = phase - std::floor(phase);
    float const ball = cycle < 0.5f ? kMoonwalkReach * (1.0f - 4.0f * cycle)
                                    : kMoonwalkReach * (4.0f * cycle - 3.0f);
    float const toes =
        1.0f - glm::smoothstep(-0.25f, 0.25f, std::sin(glm::two_pi<float>() * phase));
    float const pitch = 0.8f * toes;
    // Pivot about the planted ball: the ankle rises and comes forward as the heel lifts.
    float const forward = ball + kFoot * (1.0f - std::cos(pitch));
    float const lift = kFoot * std::sin(pitch);
    placeLeg(pose, thigh, shin, forward, 0.87f - hipDrop - lift, pitch);
}

// `standing` gives the arms: a standing pose whose hanging arms already clear the body (the baked
// idle's are spread to clear broad torsos and clothes). The moonwalk swings them from there.
void moonwalkPose(float phase, Pose const &standing, Pose &pose)
{
    constexpr float kHipDrop = 0.04f; // softly bent knees
    float const angle = glm::two_pi<float>() * phase;
    float const swing = std::cos(angle); // the left foot's reach, smoothed
    pose[index(Bone::Pelvis)].translation.y -= kHipDrop - 0.008f * std::cos(2.0f * angle);
    moonwalkLeg(pose, Bone::ThighL, Bone::ShinL, phase, kHipDrop);
    moonwalkLeg(pose, Bone::ThighR, Bone::ShinR, phase + 0.5f, kHipDrop);
    // The hips turn a little with the feet, the chest against them, so the shoulders stay square
    // and the skirt doesn't swing into the hands. The arms swing loosely, opposite the legs.
    setRotation(pose, Bone::Pelvis, rotY(0.04f * swing) * rotZ(0.03f * std::sin(angle)));
    setRotation(pose, Bone::Chest, rotX(0.07f) * rotY(-0.05f * swing));
    setRotation(pose, Bone::Head, rotX(-0.05f) * rotY(0.03f * swing));
    for (auto const &[shoulder, upper, lower, hand, side] :
         {std::tuple{Bone::ShoulderL, Bone::UpperArmL, Bone::LowerArmL, Bone::HandL, 1.0f},
          std::tuple{Bone::ShoulderR, Bone::UpperArmR, Bone::LowerArmR, Bone::HandR, -1.0f}})
    {
        float const reach = side * swing; // positive: this arm swings back
        pose[index(shoulder)].rotation = standing[index(shoulder)].rotation;
        pose[index(upper)].rotation = rotX(0.18f * reach) * standing[index(upper)].rotation;
        pose[index(lower)].rotation = standing[index(lower)].rotation * rotX(-0.3f + 0.1f * reach);
        pose[index(hand)].rotation = standing[index(hand)].rotation;
    }
}

// Samples `poseAt` over one cycle into keyframes: a rotation channel per bone plus the pelvis
// translation. The last key equals the first, so cycles loop seamlessly.
AnimationClip makeClip(
    std::string name,
    float duration,
    Pose const &restPose,
    std::function<void(float, Pose &)> const &poseAt,
    size_t keys = 24,
    bool loop = true)
{
    AnimationClip clip{.name = std::move(name), .duration = duration};
    for (size_t bone = 0; bone != kBoneCount; ++bone)
        clip.channels.push_back(
            {static_cast<int>(bone), AnimationChannel::Path::Rotation, false, {}, {}});
    clip.channels.push_back(
        {static_cast<int>(index(Bone::Pelvis)),
         AnimationChannel::Path::Translation,
         false,
         {},
         {}});

    for (size_t key = 0; key <= keys; ++key)
    {
        float const phase = static_cast<float>(loop ? key % keys : key) / static_cast<float>(keys);
        Pose pose = restPose;
        poseAt(phase, pose);

        float const time = duration * static_cast<float>(key) / static_cast<float>(keys);
        for (size_t bone = 0; bone != kBoneCount; ++bone)
        {
            glm::quat const rotation = pose[bone].rotation;
            clip.channels[bone].times.push_back(time);
            clip.channels[bone].values.emplace_back(rotation.x, rotation.y, rotation.z, rotation.w);
        }
        AnimationChannel &pelvis = clip.channels.back();
        pelvis.times.push_back(time);
        pelvis.values.emplace_back(pose[index(Bone::Pelvis)].translation, 0.0f);
    }
    return clip;
}

// One stretch of a source clip baked into a mannequin clip.
struct Segment
{
    char const *source;
    char const *name;
    float       start;              // where the baked clip starts, as a fraction of the source clip
    float       span = 1.0f;        // how much of the source clip it covers
    bool        loop = true;
    bool        reverse = false;
    bool        narrowArms = false; // the source holds its elbows out around a broad torso
    float       stance = 1.0f;      // scales how far the feet stand apart and staggered
    float       speed = 0.0f;       // travel per second when the source has no root motion
};

// Model-space position of a node in a pose.
glm::vec3 nodePosition(SkinnedModel const &model, Pose const &pose, int node)
{
    std::vector<glm::mat4> transforms;
    computeNodeTransforms(model, pose, transforms);
    glm::vec3 const position(transforms[static_cast<size_t>(node)][3]);
    return position;
}

// Brings the feet closer under the hips by `stance` (sideways from each hip, front to back from
// their midpoint), turning each whole leg at the hip so the knee keeps its bend. The hips are
// taken where they stand before swaying: measured from the swaying hips, planted feet would sway
// along and slide.
void scaleStance(SkinnedModel const &model, Pose &pose, float stance)
{
    std::vector<glm::mat4> transforms;
    computeNodeTransforms(model, pose, transforms);
    auto position = [&](Bone bone) { return glm::vec3(transforms[index(bone)][3]); };
    float const middle = 0.5f * (position(Bone::FootL).z + position(Bone::FootR).z);
    float const sway =
        pose[index(Bone::Pelvis)].translation.x - model.restPose[index(Bone::Pelvis)].translation.x;
    glm::quat const pelvis = glm::quat_cast(glm::mat3(transforms[index(Bone::Pelvis)]));
    for (auto const [thigh, foot] :
         {std::pair{Bone::ThighL, Bone::FootL}, std::pair{Bone::ThighR, Bone::FootR}})
    {
        glm::vec3 const hip = position(thigh);
        glm::vec3 const ankle = position(foot);
        float const anchor = hip.x - sway;
        glm::vec3 const target(
            anchor + (ankle.x - anchor) * stance, ankle.y, middle + (ankle.z - middle) * stance);
        glm::quat const swing =
            glm::rotation(glm::normalize(ankle - hip), glm::normalize(target - hip));
        glm::quat &rotation = pose[index(thigh)].rotation;
        rotation = glm::normalize(glm::inverse(pelvis) * swing * pelvis * rotation);
    }
}

// The lowest a foot of the source gets during the clip: its height when planted.
float plantedHeight(SkinnedModel const &rig, AnimationClip const &clip)
{
    float lowest = std::numeric_limits<float>::max();
    Pose pose = rig.restPose;
    for (size_t sample = 0; sample < 60; ++sample)
    {
        sampleClip(clip, clip.duration * static_cast<float>(sample) / 60.0f, pose);
        for (char const *foot : {"leftFoot", "rightFoot"})
            lowest = std::min(lowest, nodePosition(rig, pose, rig.humanBones.at(foot)).y);
    }
    return lowest;
}

// Bakes one segment of a source clip onto the mannequin. The retarget transfers only the hips'
// own offset, so root motion stays behind and the clip plays in place; its speed is kept.
AnimationClip bakeSegment(
    SkinnedModel const &model,
    SkinnedModel const &rig,
    Retarget const &retarget,
    AnimationClip const &clip,
    Segment const &segment)
{
    int const hips = rig.humanBones.at("hips");
    float const duration = clip.duration * segment.span;
    // Source units to mannequin units, measured at the hips like the retarget does.
    float const scale = model.restPose[index(Bone::Pelvis)].translation.y /
        std::max(nodePosition(rig, rig.restPose, hips).y, 1e-4f);
    float const planted = plantedHeight(rig, clip);
    bool const jump = std::string_view(segment.name) == "Jump";

    auto bake = [&](float phase, Pose &pose)
    {
        float const cursor =
            segment.start + (segment.reverse ? 1.0f - phase : phase) * segment.span;
        Pose source = rig.restPose;
        sampleClip(
            clip, (segment.loop ? cursor - std::floor(cursor) : cursor) * clip.duration, source);
        pose = retarget.apply(rig, model, source, 0.0f, 0.0f);
        if (segment.narrowArms)
            for (Bone const arm : {Bone::UpperArmL, Bone::UpperArmR})
            {
                // Narrow the lateral swing, keeping the forward and backward drive.
                glm::quat &rotation = pose[index(arm)].rotation;
                glm::vec3 const axis = rotation * glm::vec3(0, -1, 0);
                if (axis.y < -0.1f)
                    rotation = rotZ(-0.74f * std::atan2(axis.x, -axis.y)) * rotation;
            }
        if (segment.stance != 1.0f)
            scaleStance(model, pose, segment.stance);
        glm::vec3 &pelvis = pose[index(Bone::Pelvis)].translation;
        if (jump) // Jolt supplies the flight arc; keep the limb tuck relative to the capsule
        {
            pelvis = model.restPose[index(Bone::Pelvis)].translation;
            return;
        }
        // Plant the feet at the mannequin's ankle height after changing leg proportions. Feet
        // that are both off the ground (running) keep their flight height.
        std::vector<glm::mat4> transforms;
        computeNodeTransforms(model, pose, transforms);
        float const sole =
            std::min(transforms[index(Bone::FootL)][3].y, transforms[index(Bone::FootR)][3].y);
        float const sourceSole = std::min(
            nodePosition(rig, source, rig.humanBones.at("leftFoot")).y,
            nodePosition(rig, source, rig.humanBones.at("rightFoot")).y);
        pelvis.y += 0.05f - sole + std::max(sourceSole - planted, 0.0f) * scale;
    };

    AnimationClip baked = makeClip(
        segment.name,
        duration,
        model.restPose,
        bake,
        static_cast<size_t>(std::ceil(duration * 60.0f)),
        segment.loop);
    if (segment.loop)
    {
        Pose first = rig.restPose;
        Pose last = rig.restPose;
        sampleClip(clip, 0.0f, first);
        sampleClip(clip, clip.duration, last);
        glm::vec3 const travel = nodePosition(rig, last, hips) - nodePosition(rig, first, hips);
        float const rootSpeed = glm::length(glm::vec2(travel.x, travel.z)) * scale / clip.duration;
        baked.speed = segment.speed > 0.0f ? segment.speed : rootSpeed;
    }
    return baked;
}

// Bake once at startup so every playable appearance shares the same phase-aligned motion.
bool bakeLocomotion(SkinnedModel &model)
{
    std::filesystem::path const directory = paths::assetDirectory() / "motion";
    auto const shared = loadMotionRig(directory / "locomotion.glb");
    if (not shared)
    {
        log::warn("Shared motion unavailable: {}", shared.error());
        return false;
    }
    auto const sharedRetarget = Retarget::create(*shared, model);
    if (not sharedRetarget)
    {
        log::warn("Shared motion rig: {}", sharedRetarget.error());
        return false;
    }
    // Every gait starts at the left foot's longest reach, so they blend at matching phases.
    // Landing starts at touchdown and ends once the knees have recovered.
    std::array<Segment, 7> const sharedSegments{{
        {.source = "Idle_Loop", .name = "Idle", .start = 0.0f, .stance = 0.4f},
        {.source = "Walk_Loop", .name = "Walking", .start = 0.0f},
        {.source = "Jog_Fwd_Loop", .name = "Jogging", .start = 0.0f},
        {.source = "Sprint_Loop", .name = "Running", .start = 0.85f},
        {.source = "Walk_Loop", .name = "Backward", .start = 0.0f, .reverse = true},
        {.source = "Jump_Start", .name = "Jump", .start = 0.05f, .span = 0.95f, .loop = false},
        {.source = "Jump_Land", .name = "Landing", .start = 0.05f, .span = 0.6f, .loop = false},
    }};
    // The shared pack has no sideways running; these come from another pack until it does.
    std::array<Segment, 2> const strafeSegments{{
        {.source = "Running_Strafe_Left",
         .name = "StrafeLeft",
         .start = 0.0f,
         .narrowArms = true,
         .speed = 6.5f},
        {.source = "Running_Strafe_Right",
         .name = "StrafeRight",
         .start = 0.0f,
         .narrowArms = true,
         .speed = 6.5f},
    }};

    std::vector<AnimationClip> clips;
    auto bakeAll = [&](SkinnedModel const &rig, Retarget const &retarget, auto const &segments)
    {
        for (Segment const &segment : segments)
        {
            int const idx = rig.findClip(segment.source);
            if (idx < 0)
            {
                log::warn("Shared motion is missing {}", segment.source);
                return false;
            }
            clips.push_back(
                bakeSegment(model, rig, retarget, rig.clips[static_cast<size_t>(idx)], segment));
        }
        return true;
    };
    if (not bakeAll(*shared, *sharedRetarget, sharedSegments))
        return false;

    auto const strafe = loadMotionRig(directory / "strafe.glb");
    auto const strafeRetarget = strafe
        ? Retarget::create(*strafe, model)
        : std::expected<Retarget, std::string>(std::unexpected(strafe.error()));
    if (not strafeRetarget or not bakeAll(*strafe, *strafeRetarget, strafeSegments))
        log::warn("Sideways motion unavailable");

    model.clips = std::move(clips);
    log::info("Baked {} shared motion clips", model.clips.size());
    return true;
}

// Mannequin bones swapped with their other side when an emote is mirrored.
constexpr std::array<Bone, kBoneCount> kMirrored{
    Bone::Pelvis,
    Bone::Chest,
    Bone::Head,
    Bone::ShoulderR,
    Bone::UpperArmR,
    Bone::LowerArmR,
    Bone::HandR,
    Bone::ShoulderL,
    Bone::UpperArmL,
    Bone::LowerArmL,
    Bone::HandL,
    Bone::ThighR,
    Bone::ShinR,
    Bone::ThighL,
    Bone::ShinL,
    Bone::FootR,
    Bone::FootL,
};

bool inPart(Bone bone, BodyPart part)
{
    bool const leftArm = bone >= Bone::ShoulderL and bone <= Bone::HandL;
    bool const rightArm = bone >= Bone::ShoulderR and bone <= Bone::HandR;
    bool const lowerBody = bone == Bone::Pelvis or bone >= Bone::ThighL;
    switch (part)
    {
        case BodyPart::FullBody:
            return true;
        case BodyPart::UpperBody:
            return not lowerBody;
        case BodyPart::LowerBody:
            return lowerBody;
        case BodyPart::Arms:
            return leftArm or rightArm;
        case BodyPart::LeftArm:
            return leftArm;
        case BodyPart::RightArm:
            return rightArm;
        case BodyPart::Head:
            return bone == Bone::Head;
    }
    return false;
}

// The pose seen in a mirror at x = 0: left and right swap, and every rotation turns the other way
// about the vertical and forward axes. The mannequin's rest pose is symmetric with unrotated
// bones, so this holds for the local rotations as well.
Pose mirrored(Pose const &pose)
{
    Pose result = pose;
    for (size_t bone = 0; bone != kBoneCount; ++bone)
    {
        NodePose const &other = pose[index(kMirrored[bone])];
        glm::quat const rotation = other.rotation;
        result[bone].rotation = glm::quat(rotation.w, rotation.x, -rotation.y, -rotation.z);
        result[bone].translation = other.translation * glm::vec3(-1.0f, 1.0f, 1.0f);
    }
    return result;
}

// A motion file loaded for baking emotes, with its retarget onto the mannequin.
// MSVC's unordered_map (in SkinnedModel) may throw when moved; sources are moved only on load.
// NOLINTNEXTLINE(bugprone-exception-escape)
struct MotionSource
{
    SkinnedModel rig;
    Retarget     retarget;
};

// Loads each motion file once.
class MotionSources
{
    SkinnedModel const                                              &d_model;
    std::filesystem::path                                            d_directory;
    std::map<std::string, std::expected<MotionSource, std::string>>  d_sources;

    public:
        MotionSources(SkinnedModel const &model, std::filesystem::path directory) :
            d_model(model),
            d_directory(std::move(directory))
        {
        }

        std::expected<MotionSource, std::string> const &operator[](std::string const &file);
};

std::expected<MotionSource, std::string> const &MotionSources::operator[](std::string const &file)
{
    if (auto const found = d_sources.find(file); found != d_sources.end())
        return found->second;
    auto rig = loadMotionRig(d_directory / file);
    std::expected<MotionSource, std::string> source = std::unexpected(std::string());
    if (not rig)
        source = std::unexpected(std::format("{}: {}", file, rig.error()));
    else if (auto retarget = Retarget::create(*rig, d_model); not retarget)
        source = std::unexpected(std::format("{}: {}", file, retarget.error()));
    else
        source = MotionSource{std::move(*rig), std::move(*retarget)};
    return d_sources.emplace(file, std::move(source)).first->second;
}

// Bakes `clip` of `file` onto the mannequin, trimmed to [start, start + span].
std::expected<AnimationClip, std::string> bakeSource(
    SkinnedModel const &model,
    MotionSources &sources,
    std::string const &name,
    std::string const &file,
    std::string const &clip,
    Segment segment)
{
    auto const &source = sources[file];
    if (not source)
        return std::unexpected(source.error());
    int const found = source->rig.findClip(clip);
    if (found < 0)
    {
        std::string available;
        for (AnimationClip const &candidate : source->rig.clips)
            available += (available.empty() ? "" : ", ") + candidate.name;
        return std::unexpected(
            std::format("{} has no clip {} (it has: {})", file, clip, available));
    }
    segment.source = clip.c_str();
    segment.name = name.c_str();
    return bakeSegment(
        model,
        source->rig,
        source->retarget,
        source->rig.clips[static_cast<size_t>(found)],
        segment);
}

// One layer of an emote, baked onto the mannequin.
struct BakedLayer
{
    EmoteLayer const *layer;
    AnimationClip     clip;
    Pose              reference; // its first frame, which additive layers move relative to
};

// Resamples `base` with the emote's layers, mirroring and playback rate applied.
AnimationClip combine(
    SkinnedModel const &model,
    Emote const &emote,
    AnimationClip const &base,
    std::vector<BakedLayer> const &layers)
{
    auto poseAt = [&](float phase, Pose &pose)
    {
        float const time = phase * base.duration;
        sampleClip(base, time, pose);
        for (BakedLayer const &baked : layers)
        {
            float const length = std::max(baked.clip.duration, 1e-3f);
            Pose layerPose = model.restPose;
            sampleClip(baked.clip, emote.loop ? std::fmod(time, length) : time, layerPose);
            float const weight = baked.layer->weight;
            for (size_t bone = 0; bone != kBoneCount; ++bone)
            {
                if (not inPart(static_cast<Bone>(bone), baked.layer->part))
                    continue;
                NodePose &target = pose[bone];
                NodePose const &layer = layerPose[bone];
                NodePose const &reference = baked.reference[bone];
                bool const hips = bone == index(Bone::Pelvis);
                if (baked.layer->additive)
                {
                    glm::quat const delta = glm::inverse(reference.rotation) * layer.rotation;
                    target.rotation = glm::normalize(
                        target.rotation * glm::slerp(glm::quat(1, 0, 0, 0), delta, weight));
                    if (hips)
                        target.translation += (layer.translation - reference.translation) * weight;
                    continue;
                }
                target.rotation = glm::slerp(target.rotation, layer.rotation, weight);
                if (hips)
                    target.translation = glm::mix(target.translation, layer.translation, weight);
            }
        }
        if (emote.mirror)
            pose = mirrored(pose);
    };
    float const duration = base.duration / emote.rate;
    AnimationClip clip = makeClip(
        emote.name,
        duration,
        model.restPose,
        poseAt,
        static_cast<size_t>(std::max(std::ceil(duration * 60.0f), 1.0f)),
        emote.loop);
    clip.speed = base.speed * emote.rate;
    return clip;
}

// Bakes one emote onto the mannequin: its source clip (or a built-in one), then its layers,
// mirroring and playback rate.
std::expected<AnimationClip, std::string>
bakeEmote(SkinnedModel const &model, MotionSources &sources, Emote const &emote)
{
    Segment const segment{
        .source = "",
        .name = "",
        .start = emote.start,
        .span = emote.span,
        .loop = emote.loop,
        .reverse = emote.reverse,
        .stance = emote.stance,
    };
    std::expected<AnimationClip, std::string> base = std::unexpected(std::string());
    if (emote.file.empty())
    {
        int const builtin = model.findClip(emote.clip);
        if (builtin < 0)
            return std::unexpected(std::format("no built-in clip {}", emote.clip));
        base = model.clips[static_cast<size_t>(builtin)];
        base->name = emote.name;
    }
    else
        base = bakeSource(model, sources, emote.name, emote.file, emote.clip, segment);
    if (not base)
        return base;
    if (emote.layers.empty() and not emote.mirror and emote.rate == 1.0f)
        return base;

    std::vector<BakedLayer> layers;
    for (EmoteLayer const &layer : emote.layers)
    {
        Segment const layerSegment{
            .source = "",
            .name = "",
            .start = layer.start,
            .span = layer.span,
            .loop = emote.loop,
            .stance = emote.stance,
        };
        auto clip = bakeSource(model, sources, emote.name, layer.file, layer.clip, layerSegment);
        if (not clip)
            return std::unexpected(std::format("layer: {}", clip.error()));
        Pose reference = model.restPose;
        sampleClip(*clip, 0.0f, reference);
        layers.push_back({&layer, std::move(*clip), std::move(reference)});
    }
    return combine(model, emote, *base, layers);
}

// The emote manifests in assets/motion/: emotes.json (published) and emotes.private.json
// (git-ignored, never published). Every clip of a .private. motion file that no emote uses
// becomes an emote too, so a private animation plays without a manifest entry. Returns the
// emotes that baked; their clips are added to the mannequin.
std::vector<Emote> bakeEmotes(SkinnedModel &model)
{
    std::filesystem::path const directory = paths::assetDirectory() / "motion";
    std::vector<Emote> wanted;
    for (char const *filename : {"emotes.json", "emotes.private.json"})
    {
        std::filesystem::path const path = directory / filename;
        if (not std::filesystem::exists(path))
            continue;
        auto manifest = loadEmoteManifest(path);
        if (not manifest)
        {
            log::warn("Emotes: {}", manifest.error());
            continue;
        }
        for (std::string const &error : manifest->errors)
            log::warn("Emotes: {}", error);
        wanted.insert(wanted.end(), manifest->emotes.begin(), manifest->emotes.end());
    }

    std::set<std::pair<std::string, std::string>> used; // (file, clip) pairs the manifests name
    for (Emote const &emote : wanted)
    {
        used.emplace(emote.file, emote.clip);
        for (EmoteLayer const &layer : emote.layers)
            used.emplace(layer.file, layer.clip);
    }
    std::error_code error;
    std::vector<std::filesystem::path> privateFiles;
    for (auto const &entry : std::filesystem::directory_iterator(directory, error))
    {
        std::string const filename = entry.path().filename().string();
        std::string const extension = entry.path().extension().string();
        if (filename.contains(".private.") and
            (extension == ".glb" or extension == ".gltf" or extension == ".vrm"))
            privateFiles.push_back(entry.path());
    }
    std::ranges::sort(privateFiles);
    MotionSources sources(model, directory);
    for (std::filesystem::path const &path : privateFiles)
    {
        std::string const file = path.filename().string();
        auto const &source = sources[file];
        if (not source)
        {
            log::warn("Private motion unavailable: {}", source.error());
            continue;
        }
        for (AnimationClip const &clip : source->rig.clips)
            if (not clip.channels.empty() and not used.contains({file, clip.name}))
                wanted.push_back({.name = clip.name, .file = file, .clip = clip.name});
    }

    std::vector<Emote> baked;
    std::vector<AnimationClip> clips;
    for (Emote const &emote : wanted)
    {
        if (model.findClip(emote.name) >= 0 and emote.file.empty() and emote.clip == emote.name)
        {
            baked.push_back(emote); // a built-in clip under its own name: nothing to bake
            continue;
        }
        bool const taken =
            model.findClip(emote.name) >= 0 or
            std::ranges::any_of(
                clips, [&](AnimationClip const &clip) { return clip.name == emote.name; });
        if (taken)
        {
            log::warn("Emote {}: the name is already taken", emote.name);
            continue;
        }
        auto clip = bakeEmote(model, sources, emote);
        if (not clip)
        {
            log::warn("Emote {}: {}", emote.name, clip.error());
            continue;
        }
        clips.push_back(std::move(*clip));
        baked.push_back(emote);
    }
    for (AnimationClip &clip : clips)
        model.clips.push_back(std::move(clip));
    for (Emote const &emote : baked)
        if (not emote.then.empty() and
            std::ranges::none_of(baked, [&](Emote const &next) { return next.name == emote.then; }))
            log::warn("Emote {}: continues with {}, which is not an emote", emote.name, emote.then);
    log::info("Baked {} emotes", baked.size());
    return baked;
}

} // namespace

Mannequin buildMannequin(float height)
{
    SkinnedModel model;
    buildSkeleton(model);
    buildBody(model.mesh);

    if (bakeLocomotion(model))
    {
        model.clips.push_back(makeClip("Slide", 1.0f, model.restPose, slidePose));
        // An emote. Its speed is how fast the player glides backwards for the feet to stay put.
        Pose standing = model.restPose;
        if (int const idle = model.findClip("Idle"); idle >= 0)
            sampleClip(model.clips[static_cast<size_t>(idle)], 0.0f, standing);
        AnimationClip moonwalk = makeClip(
            "Moonwalk",
            kMoonwalkCycle,
            model.restPose,
            [&standing](float phase, Pose &pose) { moonwalkPose(phase, standing, pose); },
            static_cast<size_t>(kMoonwalkCycle * 60.0f));
        moonwalk.speed = kMoonwalkSpeed;
        model.clips.push_back(std::move(moonwalk));
        std::vector<Emote> emotes = bakeEmotes(model);
        fitToHeight(model, height);
        return {.model = std::move(model), .emotes = std::move(emotes)};
    }

    Gait const walk{0.45f, 0.10f, 0.50f, 0.35f, 0.25f, 0.04f, 0.08f, 0.025f};
    Gait const run{0.85f, 0.20f, 0.95f, 0.59f, 1.12f, 0.15f, 0.15f, 0.06f};

    model.clips.push_back(makeClip("Idle", 8.0f, model.restPose, idlePose));
    model.clips.push_back(makeClip(
        "Walking",
        1.0f,
        model.restPose,
        [&](float phase, Pose &pose) { gaitPose(walk, phase, pose); }));
    model.clips.back().speed = 1.4f; // roughly the stride of these leg swings
    model.clips.push_back(makeClip(
        "Running",
        0.7f,
        model.restPose,
        [&](float phase, Pose &pose)
        {
            gaitPose(run, phase, pose);
            float const contactPhase = phase - 0.25f;
            float const hipOffset =
                -0.055f - 0.035f * std::cos(2.0f * glm::two_pi<float>() * (contactPhase - 0.10f));
            pose[index(Bone::Pelvis)].translation.y =
                model.restPose[index(Bone::Pelvis)].translation.y + hipOffset;
            runLeg(pose, Bone::ThighL, Bone::ShinL, contactPhase, hipOffset);
            runLeg(pose, Bone::ThighR, Bone::ShinR, contactPhase + 0.5f, hipOffset);
        }));
    model.clips.back().speed = 2.5f; // the planted ankle's travel in runLeg
    model.clips.push_back(makeClip("Jump", 1.0f, model.restPose, jumpPose));
    model.clips.push_back(makeClip("Slide", 1.0f, model.restPose, slidePose));

    fitToHeight(model, height);
    return {.model = std::move(model), .emotes = {}};
}

} // namespace grphx
