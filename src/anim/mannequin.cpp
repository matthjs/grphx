#include "anim/mannequin.hpp"

#include <glm/gtc/constants.hpp>

#include <algorithm>
#include <cmath>
#include <functional>
#include <string>

namespace grphx
{

namespace
{

enum class Bone : uint32_t
{
    Pelvis,
    Chest,
    Head,
    UpperArmL,
    LowerArmL,
    UpperArmR,
    LowerArmR,
    ThighL,
    ShinL,
    ThighR,
    ShinR,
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
        {Bone::UpperArmL, Bone::Chest, {0.21f, 0.36f, 0.0f}},
        {Bone::LowerArmL, Bone::UpperArmL, {0.0f, -0.29f, 0.0f}},
        {Bone::UpperArmR, Bone::Chest, {-0.21f, 0.36f, 0.0f}},
        {Bone::LowerArmR, Bone::UpperArmR, {0.0f, -0.29f, 0.0f}},
        {Bone::ThighL, Bone::Pelvis, {0.10f, -0.06f, 0.0f}},
        {Bone::ShinL, Bone::ThighL, {0.0f, -0.44f, 0.0f}},
        {Bone::ThighR, Bone::Pelvis, {-0.10f, -0.06f, 0.0f}},
        {Bone::ShinR, Bone::ThighR, {0.0f, -0.44f, 0.0f}},
    };

    model.humanBones = {
        {"hips", static_cast<int>(Bone::Pelvis)},
        {"spine", static_cast<int>(Bone::Chest)},
        {"head", static_cast<int>(Bone::Head)},
        {"leftUpperArm", static_cast<int>(Bone::UpperArmL)},
        {"leftLowerArm", static_cast<int>(Bone::LowerArmL)},
        {"rightUpperArm", static_cast<int>(Bone::UpperArmR)},
        {"rightLowerArm", static_cast<int>(Bone::LowerArmR)},
        {"leftUpperLeg", static_cast<int>(Bone::ThighL)},
        {"leftLowerLeg", static_cast<int>(Bone::ShinL)},
        {"rightUpperLeg", static_cast<int>(Bone::ThighR)},
        {"rightLowerLeg", static_cast<int>(Bone::ShinR)},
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
        addCapsule(mesh, {0.0f, -0.31f, 0.0f}, {0.0f, -0.31f, 0.0f}, 0.055f, kAccent, lower);
    }

    for (auto const &[thigh, shin] :
         {std::pair{Bone::ThighL, Bone::ShinL}, std::pair{Bone::ThighR, Bone::ShinR}})
    {
        addCapsule(mesh, {0.0f, 0.0f, 0.0f}, {0.0f, -0.42f, 0.0f}, 0.08f, kBody, thigh);
        addCapsule(mesh, {0.0f, 0.0f, 0.0f}, {0.0f, -0.40f, 0.0f}, 0.06f, kBody, shin);
        addCapsule(mesh, {0.0f, -0.43f, 0.03f}, {0.0f, -0.43f, 0.13f}, 0.045f, kAccent, shin);
    }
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

void gaitPose(Gait const &gait, float phase, Pose &pose)
{
    float const angle = glm::two_pi<float>() * phase;
    float const swing = std::sin(angle);
    float const passing = std::cos(angle); // > 0 while the left leg passes under the body

    setRotation(pose, Bone::ThighL, rotX(-gait.legSwing * swing));
    setRotation(pose, Bone::ThighR, rotX(gait.legSwing * swing));
    setRotation(pose, Bone::ShinL, rotX(gait.kneeBase + gait.kneeBend * (0.5f + 0.5f * passing)));
    setRotation(pose, Bone::ShinR, rotX(gait.kneeBase + gait.kneeBend * (0.5f - 0.5f * passing)));

    setRotation(pose, Bone::UpperArmL, rotX(gait.armSwing * swing) * rotZ(0.10f));
    setRotation(pose, Bone::UpperArmR, rotX(-gait.armSwing * swing) * rotZ(-0.10f));
    setRotation(pose, Bone::LowerArmL, rotX(-gait.elbowBend));
    setRotation(pose, Bone::LowerArmR, rotX(-gait.elbowBend));

    setRotation(pose, Bone::Chest, rotX(gait.lean) * rotY(gait.twist * swing));
    setRotation(pose, Bone::Pelvis, rotY(-gait.twist * 0.8f * swing));
    setRotation(pose, Bone::Head, rotX(-gait.lean * 0.6f));
    pose[index(Bone::Pelvis)].translation.y += gait.bob * std::cos(2.0f * angle) - gait.bob;
}

void idlePose(float phase, Pose &pose)
{
    float const breath = std::sin(glm::two_pi<float>() * phase);
    setRotation(pose, Bone::Chest, rotX(0.02f * breath));
    setRotation(pose, Bone::Head, rotY(0.08f * breath));
    setRotation(pose, Bone::UpperArmL, rotZ(0.08f + 0.02f * breath));
    setRotation(pose, Bone::UpperArmR, rotZ(-0.08f - 0.02f * breath));
    setRotation(pose, Bone::LowerArmL, rotX(-0.15f));
    setRotation(pose, Bone::LowerArmR, rotX(-0.15f));
    pose[index(Bone::Pelvis)].translation.y += 0.006f * breath;
}

void jumpPose(float, Pose &pose)
{
    setRotation(pose, Bone::ThighL, rotX(-0.9f));
    setRotation(pose, Bone::ShinL, rotX(1.3f));
    setRotation(pose, Bone::ThighR, rotX(-0.25f));
    setRotation(pose, Bone::ShinR, rotX(0.6f));
    setRotation(pose, Bone::UpperArmL, rotZ(0.9f) * rotX(-0.4f));
    setRotation(pose, Bone::UpperArmR, rotZ(-0.9f) * rotX(-0.4f));
    setRotation(pose, Bone::LowerArmL, rotX(-0.5f));
    setRotation(pose, Bone::LowerArmR, rotX(-0.5f));
    setRotation(pose, Bone::Chest, rotX(0.1f));
}

// Low and leaning back: the leading leg stretched forward, the other folded under.
void slidePose(float, Pose &pose)
{
    pose[index(Bone::Pelvis)].translation.y -= 0.5f;
    setRotation(pose, Bone::ThighL, rotX(-1.35f));
    setRotation(pose, Bone::ShinL, rotX(0.2f));
    setRotation(pose, Bone::ThighR, rotX(-0.5f));
    setRotation(pose, Bone::ShinR, rotX(1.9f));
    setRotation(pose, Bone::Chest, rotX(-0.45f));
    setRotation(pose, Bone::Head, rotX(0.35f));
    setRotation(pose, Bone::UpperArmL, rotZ(0.5f) * rotX(0.5f));
    setRotation(pose, Bone::LowerArmL, rotX(-0.4f));
    setRotation(pose, Bone::UpperArmR, rotX(-0.7f) * rotZ(-0.3f));
    setRotation(pose, Bone::LowerArmR, rotX(-0.4f));
}

// Samples `poseAt` over one cycle into keyframes: a rotation channel per bone plus the pelvis
// translation. The last key equals the first, so cycles loop seamlessly.
AnimationClip makeClip(
    std::string name,
    float duration,
    Pose const &restPose,
    std::function<void(float, Pose &)> const &poseAt)
{
    constexpr size_t kKeys = 24;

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

    for (size_t key = 0; key <= kKeys; ++key)
    {
        float const phase = static_cast<float>(key % kKeys) / kKeys;
        Pose pose = restPose;
        poseAt(phase, pose);

        float const time = duration * static_cast<float>(key) / kKeys;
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

} // namespace

SkinnedModel buildMannequin(float height)
{
    SkinnedModel model;
    buildSkeleton(model);
    buildBody(model.mesh);

    Gait const walk{0.45f, 0.10f, 0.50f, 0.35f, 0.25f, 0.04f, 0.08f, 0.025f};
    Gait const run{0.85f, 0.20f, 0.95f, 0.70f, 1.30f, 0.18f, 0.15f, 0.06f};

    model.clips.push_back(makeClip("Idle", 3.0f, model.restPose, idlePose));
    model.clips.push_back(makeClip(
        "Walking",
        1.0f,
        model.restPose,
        [&](float phase, Pose &pose) { gaitPose(walk, phase, pose); }));
    model.clips.push_back(makeClip(
        "Running",
        0.7f,
        model.restPose,
        [&](float phase, Pose &pose) { gaitPose(run, phase, pose); }));
    model.clips.push_back(makeClip("Jump", 1.0f, model.restPose, jumpPose));
    model.clips.push_back(makeClip("Slide", 1.0f, model.restPose, slidePose));

    fitToHeight(model, height);
    return model;
}

} // namespace grphx
