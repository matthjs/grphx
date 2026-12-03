#include "anim/mannequin.hpp"

#include "anim/retarget.hpp"
#include "core/log.hpp"
#include "core/paths.hpp"

#include <glm/gtc/constants.hpp>
#include <glm/gtx/quaternion.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <limits>
#include <string>
#include <string_view>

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
// Low and leaning back: the leading leg stretched forward, the other folded under.
void slidePose(float phase, Pose &pose)
{
    float const brace = 0.5f - 0.5f * std::cos(glm::two_pi<float>() * phase);
    pose[index(Bone::Pelvis)].translation.y -= 0.45f + 0.05f * brace;
    setRotation(pose, Bone::Pelvis, rotY(0.12f + 0.10f * brace));
    float const down = 0.87f - (0.45f + 0.05f * brace);
    placeLeg(pose, Bone::ThighL, Bone::ShinL, 0.59f + 0.13f * brace, down, -0.10f);
    placeLeg(pose, Bone::ThighR, Bone::ShinR, -0.12f - 0.08f * brace, down - 0.045f, 0.48f);
    setRotation(pose, Bone::Chest, rotY(-0.12f) * rotX(-0.30f - 0.15f * brace));
    setRotation(pose, Bone::Head, rotX(0.35f));
    setRotation(pose, Bone::UpperArmL, rotZ(0.32f + 0.18f * brace) * rotX(0.35f + 0.15f * brace));
    setRotation(pose, Bone::LowerArmL, rotX(-0.4f));
    setRotation(pose, Bone::UpperArmR, rotX(-0.48f - 0.22f * brace) * rotZ(-0.22f - 0.08f * brace));
    setRotation(pose, Bone::LowerArmR, rotX(-0.4f));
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
    AnimationClip clip{std::move(name), duration, {}};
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

// Two-bone leg IK on the shared rig: moves the knee in its current bend plane so the ankle
// reaches `target`, and keeps the foot's model-space orientation.
void reachAnkle(Pose &pose, SkinnedModel const &model, bool left, glm::vec3 target, glm::vec3 pole)
{
    size_t const thigh = index(left ? Bone::ThighL : Bone::ThighR);
    size_t const shin = index(left ? Bone::ShinL : Bone::ShinR);
    size_t const foot = index(left ? Bone::FootL : Bone::FootR);
    std::vector<glm::mat4> transforms;
    computeNodeTransforms(model, pose, transforms);
    glm::vec3 const hip(transforms[thigh][3]);
    glm::vec3 const knee(transforms[shin][3]);
    glm::vec3 const ankle(transforms[foot][3]);
    float const femur = glm::length(knee - hip);
    float const tibia = glm::length(ankle - knee);
    glm::vec3 const reach = target - hip;
    float const distance =
        std::clamp(glm::length(reach), std::abs(femur - tibia) + 1e-4f, (femur + tibia) * 0.999f);
    glm::vec3 const along = glm::normalize(reach);
    glm::vec3 const bend = glm::normalize(pole - along * glm::dot(pole, along));
    float const toKnee = (femur * femur - tibia * tibia + distance * distance) / (2.0f * distance);
    glm::vec3 const newKnee =
        hip + along * toKnee + bend * std::sqrt(std::max(femur * femur - toKnee * toKnee, 0.0f));
    glm::vec3 const newAnkle = hip + along * distance;

    glm::quat const pelvisWorld =
        glm::quat_cast(glm::mat3(transforms[static_cast<size_t>(model.parents[thigh])]));
    glm::quat const footWorld = glm::quat_cast(glm::mat3(transforms[foot]));
    glm::quat const thighWorld =
        glm::rotation(glm::normalize(knee - hip), glm::normalize(newKnee - hip)) *
        glm::quat_cast(glm::mat3(transforms[thigh]));
    glm::quat const swungShin = thighWorld * pose[shin].rotation;
    glm::vec3 const shinAxis = swungShin * glm::normalize(pose[foot].translation);
    glm::quat const shinWorld =
        glm::rotation(shinAxis, glm::normalize(newAnkle - newKnee)) * swungShin;
    pose[thigh].rotation = glm::normalize(glm::inverse(pelvisWorld) * thighWorld);
    pose[shin].rotation = glm::normalize(glm::inverse(thighWorld) * shinWorld);
    pose[foot].rotation = glm::normalize(glm::inverse(shinWorld) * footWorld);
}

// KayKit's chunky gaits drop the hips by up to a quarter of the leg length within two frames,
// which reads as a stiff jolt on realistic proportions. Ease the hip height into a smooth bob of
// at most `maxBob` metres and re-solve the legs so every ankle keeps its baked position.
void easeHipBob(AnimationClip &clip, SkinnedModel const &model, float maxBob)
{
    AnimationChannel &pelvis = clip.channels.back();
    size_t const keys = pelvis.values.size() - 1; // the last key repeats the first
    if (keys < 4)
        return;
    std::vector<Pose> poses(keys, model.restPose);
    std::vector<float> height(keys);
    for (size_t key = 0; key < keys; ++key)
    {
        for (size_t bone = 0; bone < kBoneCount; ++bone)
        {
            glm::vec4 const value = clip.channels[bone].values[key];
            poses[key][bone].rotation = glm::quat(value.w, value.x, value.y, value.z);
        }
        poses[key][index(Bone::Pelvis)].translation = glm::vec3(pelvis.values[key]);
        height[key] = pelvis.values[key].y;
    }

    // Three circular box passes approximate a Gaussian of about a sixth of a step.
    std::vector<float> smooth = height;
    size_t const radius = std::max<size_t>(1, keys / 12);
    for (size_t pass = 0; pass < 3; ++pass)
    {
        std::vector<float> const source = smooth;
        for (size_t key = 0; key < keys; ++key)
        {
            float sum = 0.0f;
            for (size_t offset = 0; offset <= 2 * radius; ++offset)
                sum += source[(key + keys + offset - radius) % keys];
            smooth[key] = sum / static_cast<float>(2 * radius + 1);
        }
    }
    auto const [low, high] = std::ranges::minmax(smooth);
    float const mean = 0.5f * (low + high);
    float const scale = high - low > maxBob ? maxBob / (high - low) : 1.0f;

    for (size_t key = 0; key < keys; ++key)
    {
        Pose &pose = poses[key];
        std::vector<glm::mat4> transforms;
        computeNodeTransforms(model, pose, transforms);
        std::array<glm::vec3, 2> ankles{};
        std::array<glm::vec3, 2> poles{};
        float slack = std::numeric_limits<float>::max();
        for (bool const left : {true, false})
        {
            glm::vec3 const hip(transforms[index(left ? Bone::ThighL : Bone::ThighR)][3]);
            glm::vec3 const knee(transforms[index(left ? Bone::ShinL : Bone::ShinR)][3]);
            glm::vec3 const ankle(transforms[index(left ? Bone::FootL : Bone::FootR)][3]);
            glm::vec3 const leg = glm::normalize(ankle - hip);
            glm::vec3 const pole = knee - hip - leg * glm::dot(knee - hip, leg);
            ankles[left ? 0 : 1] = ankle;
            // A straight knee has no bend plane; bend it forward, like a real knee.
            poles[left ? 0 : 1] = glm::dot(pole, pole) > 1e-8f ? pole : glm::vec3(0.0f, 0.0f, 1.0f);
            float const reach =
                glm::length(knee - hip) + glm::length(ankle - knee) - glm::length(ankle - hip);
            slack = std::min(slack, 0.97f * reach);
        }
        // Raising the hips may only use the leg's remaining extension, or the foot would float.
        float const raise = std::min(mean + (smooth[key] - mean) * scale - height[key], slack);
        pose[index(Bone::Pelvis)].translation.y += raise;
        for (bool const left : {true, false})
            reachAnkle(pose, model, left, ankles[left ? 0 : 1], poles[left ? 0 : 1]);
    }

    for (size_t key = 0; key <= keys; ++key)
    {
        Pose const &pose = poses[key % keys];
        for (size_t bone = 0; bone < kBoneCount; ++bone)
        {
            glm::quat const rotation = pose[bone].rotation;
            clip.channels[bone].values[key] = {rotation.x, rotation.y, rotation.z, rotation.w};
        }
        pelvis.values[key] = glm::vec4(pose[index(Bone::Pelvis)].translation, 0.0f);
    }
}

// Bake once at startup so every playable appearance shares the same phase-aligned motion.
bool bakeLocomotion(SkinnedModel &model)
{
    auto const rig = loadMotionRig(paths::assetDirectory() / "motion" / "locomotion.glb");
    if (not rig)
    {
        log::warn("Shared motion unavailable: {}", rig.error());
        return false;
    }
    auto const retarget = Retarget::create(*rig, model);
    if (not retarget)
    {
        log::warn("Shared motion rig: {}", retarget.error());
        return false;
    }
    struct Segment
    {
        char const *source;
        char const *name;
        float       start;
        float       span;
        bool        loop;
    };
    // Both gaits start at maximal left-foot reach. Takeoff and recovery split at sole contact.
    constexpr std::array<Segment, 8> kSegments{{
        {"Idle", "Idle", 0.0f, 1.0f, true},
        {"Walking_A", "Walking", 0.88333f, 1.0f, true},
        {"Running_A", "Running", 0.0f, 1.0f, true},
        {"Running_Strafe_Left", "StrafeLeft", 0.0f, 1.0f, true},
        {"Running_Strafe_Right", "StrafeRight", 0.0f, 1.0f, true},
        {"Walking_Backwards", "Backward", 0.0f, 1.0f, true},
        {"Jump_Full_Long", "Jump", 0.12f, 0.65f, false},
        {"Jump_Land", "Landing", 0.25f, 0.55f, false},
    }};
    std::vector<AnimationClip> clips;
    for (Segment const &segment : kSegments)
    {
        int const idx = rig->findClip(segment.source);
        if (idx < 0)
        {
            log::warn("Shared motion is missing {}", segment.source);
            return false;
        }
        AnimationClip const &clip = rig->clips[static_cast<size_t>(idx)];
        float const duration = clip.duration * segment.span;
        auto bake = [&](float phase, Pose &pose)
        {
            float const cursor = segment.start + phase * segment.span;
            Pose source = rig->restPose;
            sampleClip(
                clip,
                (segment.loop ? cursor - std::floor(cursor) : cursor) * clip.duration,
                source);
            pose = retarget->apply(*rig, model, source, 0.0f, 0.0f);
            // The broad source torso holds its elbows out. On the shared slender rig, narrow
            // the lateral swing while preserving the authored forward and backward drive.
            for (Bone const arm : {Bone::UpperArmL, Bone::UpperArmR})
            {
                glm::quat &rotation = pose[index(arm)].rotation;
                glm::vec3 const axis = rotation * glm::vec3(0, -1, 0);
                if (axis.y < -0.1f)
                    rotation = rotZ(-0.74f * std::atan2(axis.x, -axis.y)) * rotation;
            }
            // Jolt supplies the flight arc. Keep the limb tuck relative to the moving capsule.
            if (std::string_view(segment.name) == "Jump")
                pose[index(Bone::Pelvis)].translation.y =
                    model.restPose[index(Bone::Pelvis)].translation.y;
            else
            {
                // Preserve stance after changing leg proportions. Running retains its flight time.
                std::vector<glm::mat4> transforms;
                computeNodeTransforms(model, pose, transforms);
                float const sole = std::min(
                    transforms[index(Bone::FootL)][3].y, transforms[index(Bone::FootR)][3].y);
                computeNodeTransforms(*rig, source, transforms);
                float const sourceSole = std::min(
                    transforms[static_cast<size_t>(rig->humanBones.at("leftFoot"))][3].y,
                    transforms[static_cast<size_t>(rig->humanBones.at("rightFoot"))][3].y);
                pose[index(Bone::Pelvis)].translation.y += 0.05f - sole +
                    (std::string_view(segment.name) == "Running"
                         ? std::max(sourceSole - 0.15f, 0.0f)
                         : 0.0f);
            }
        };
        clips.push_back(makeClip(
            segment.name,
            duration,
            model.restPose,
            bake,
            static_cast<size_t>(std::ceil(duration * 60.0f)),
            segment.loop));
        std::string_view const name = segment.name;
        if (segment.loop and name != "Idle")
            easeHipBob(
                clips.back(), model, name == "Walking" or name == "Backward" ? 0.04f : 0.065f);
    }
    model.clips = std::move(clips);
    log::info("Baked {} shared motion clips", model.clips.size());
    return true;
}

} // namespace

void applyRelaxedGait(
    Pose &pose, Pose &scratch, Pose const &rest, float time, float gait, float weight)
{
    scratch = rest;
    idlePose(std::fmod(time, 8.0f) / 8.0f, scratch);
    float const moving = glm::smoothstep(0.0f, 1.0f, gait);
    float const running = glm::smoothstep(1.0f, 2.0f, gait);
    // Let the authored feet take over as the character leaves the standing weight shift.
    blendPoses(pose, scratch, weight * (1.0f - moving), pose);
    float const influence = moving * weight;
    for (bool const left : {true, false})
    {
        size_t const arm = index(left ? Bone::UpperArmL : Bone::UpperArmR);
        size_t const elbow = index(left ? Bone::LowerArmL : Bone::LowerArmR);
        size_t const thigh = index(left ? Bone::ThighL : Bone::ThighR);
        glm::vec3 const legAxis = pose[thigh].rotation * glm::vec3(0, -1, 0);
        glm::vec3 const armAxis = pose[arm].rotation * glm::vec3(0, -1, 0);
        // Opposite arm and leg advance together, even if motion matching changes stride phase.
        float const drive = glm::clamp(0.72f * legAxis.z - 0.28f * armAxis.z, -0.85f, 0.85f);
        float const side = left ? 1.0f : -1.0f;
        glm::quat const swing =
            rotZ(side * (0.08f + 0.04f * running)) * rotX(drive * glm::mix(0.68f, 1.0f, running));
        float const bend = glm::mix(0.29f, 1.22f, running) - drive * 0.22f;
        pose[arm].rotation = glm::slerp(pose[arm].rotation, swing, influence);
        pose[elbow].rotation = glm::slerp(pose[elbow].rotation, rotX(-bend), influence);
    }
}

SkinnedModel buildMannequin(float height)
{
    SkinnedModel model;
    buildSkeleton(model);
    buildBody(model.mesh);

    if (bakeLocomotion(model))
    {
        model.clips.push_back(makeClip("Slide", 1.0f, model.restPose, slidePose));
        fitToHeight(model, height);
        return model;
    }

    Gait const walk{0.45f, 0.10f, 0.50f, 0.35f, 0.25f, 0.04f, 0.08f, 0.025f};
    Gait const run{0.85f, 0.20f, 0.95f, 0.59f, 1.12f, 0.15f, 0.15f, 0.06f};

    model.clips.push_back(makeClip("Idle", 8.0f, model.restPose, idlePose));
    model.clips.push_back(makeClip(
        "Walking",
        1.0f,
        model.restPose,
        [&](float phase, Pose &pose) { gaitPose(walk, phase, pose); }));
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
    model.clips.push_back(makeClip("Jump", 1.0f, model.restPose, jumpPose));
    model.clips.push_back(makeClip("Slide", 1.0f, model.restPose, slidePose));

    fitToHeight(model, height);
    return model;
}

} // namespace grphx
