#include "game/player.hpp"

#include "core/smoothing.hpp"

#include <Jolt/Physics/Collision/Shape/CapsuleShape.h>
#include <Jolt/Physics/Collision/Shape/RotatedTranslatedShape.h>

#include <glm/gtc/constants.hpp>
#include <glm/gtc/matrix_transform.hpp>

#include <algorithm>
#include <cmath>

namespace grphx
{

namespace
{

constexpr float kCapsuleRadius = 0.35f;
constexpr float kCapsuleHalfHeight =
    0.55f; // cylinder part; total height = 2 * (0.55 + 0.35) = 1.8 m

float wrapAngle(float a)
{
    while (a > glm::pi<float>())
        a -= glm::two_pi<float>();
    while (a < -glm::pi<float>())
        a += glm::two_pi<float>();
    return a;
}

} // namespace

Player::Player(Physics &physics, SkinnedModel const &model, glm::vec3 spawnPosition) :
    d_physics(physics),
    d_model(model)
{
    JPH::Ref<JPH::CharacterVirtualSettings> settings = new JPH::CharacterVirtualSettings();
    settings->mMaxSlopeAngle = JPH::DegreesToRadians(50.0f);
    settings->mMass = 70.0f;
    settings->mMaxStrength = 400.0f; // how hard the player can push crates
    settings->mCharacterPadding = 0.02f;
    settings->mPenetrationRecoverySpeed = 1.0f;
    settings->mPredictiveContactDistance = 0.1f;
    settings->mBackFaceMode = JPH::EBackFaceMode::CollideWithBackFaces;
    // Capsule shifted up so the character's position is at its feet.
    settings->mShape = JPH::RotatedTranslatedShapeSettings(
                           JPH::Vec3(0, kCapsuleHalfHeight + kCapsuleRadius, 0),
                           JPH::Quat::sIdentity(),
                           new JPH::CapsuleShape(kCapsuleHalfHeight, kCapsuleRadius))
                           .Create()
                           .Get();
    settings->mSupportingVolume = JPH::Plane(JPH::Vec3::sAxisY(), -kCapsuleRadius);

    d_character = new JPH::CharacterVirtual(
        settings, JPH::RVec3(toJolt(spawnPosition)), JPH::Quat::sIdentity(), 0, &physics.system());

    d_idleClip = model.findClip("Idle");
    d_walkClip = model.findClip("Walking");
    d_runClip = model.findClip("Running");
    d_jumpClip = model.findClip("Jump");
    animate(0.0f);
}

Player::~Player() = default;

void Player::update(float dt, PlayerInput const &input, float cameraYawDegrees, bool faceCamera)
{
    if (dt <= 0.0f)
        return;

    // Input direction relative to the camera, flattened onto the ground plane.
    glm::vec3 const camForward = directionFromAngles(cameraYawDegrees, 0.0f);
    glm::vec3 const camRight = glm::normalize(glm::cross(camForward, glm::vec3(0, 1, 0)));
    glm::vec3 wish = camForward * input.move.y + camRight * input.move.x;
    if (glm::length(wish) > 1.0f)
        wish = glm::normalize(wish);
    d_desiredVelocity = wish * (input.sprint ? d_tuning.sprintSpeed : d_tuning.runSpeed);

    d_character->UpdateGroundVelocity();
    JPH::Vec3 const current = d_character->GetLinearVelocity();
    JPH::Vec3 const groundVelocity = d_character->GetGroundVelocity();
    bool const onGround =
        d_character->GetGroundState() == JPH::CharacterVirtual::EGroundState::OnGround;

    // Horizontal: ease towards the desired velocity (less control in the air).
    glm::vec3 horizontal(current.GetX(), 0.0f, current.GetZ());
    float const acceleration = onGround ? d_tuning.groundAcceleration : d_tuning.airAcceleration;
    horizontal = glm::mix(horizontal, d_desiredVelocity, smoothingFactor(acceleration, dt));

    // Vertical: stick to the ground, jump, or keep falling.
    JPH::Vec3 const gravity = d_physics.system().GetGravity() * d_tuning.gravityScale;
    JPH::Vec3 velocity;
    if (onGround and current.GetY() - groundVelocity.GetY() < 0.1f)
    {
        velocity = groundVelocity;
        if (input.jumpPressed)
        {
            velocity += JPH::Vec3(0, d_tuning.jumpSpeed, 0);
            d_jumpTime = 0.0f;
        }
    }
    else
        velocity = JPH::Vec3(0, current.GetY(), 0);
    velocity += gravity * dt;
    velocity += toJolt(horizontal);
    d_character->SetLinearVelocity(velocity);

    JPH::CharacterVirtual::ExtendedUpdateSettings updateSettings;
    d_character->ExtendedUpdate(
        dt,
        gravity,
        updateSettings,
        d_physics.system().GetDefaultBroadPhaseLayerFilter(physics_layers::kMoving),
        d_physics.system().GetDefaultLayerFilter(physics_layers::kMoving),
        {},
        {},
        d_physics.tempAllocator());

    // Turn to face the movement direction (or the camera direction in first person).
    float targetYaw = d_facingYaw;
    if (faceCamera)
        targetYaw = std::atan2(camForward.x, camForward.z);
    else if (glm::length(horizontal) > 0.5f)
        targetYaw = std::atan2(horizontal.x, horizontal.z);
    d_facingYaw = wrapAngle(
        d_facingYaw + wrapAngle(targetYaw - d_facingYaw) * smoothingFactor(d_tuning.turnSpeed, dt));

    d_jumpTime += dt;
}

void Player::animate(float dt)
{
    float const speed = horizontalSpeed();

    // Blend parameter: 0 = idle, 1 = walk, 2 = run.
    constexpr float kWalkSpeed = 2.0f;
    float const target = speed < kWalkSpeed
        ? speed / kWalkSpeed
        : 1.0f + std::clamp((speed - kWalkSpeed) / (d_tuning.runSpeed - kWalkSpeed), 0.0f, 1.0f);
    d_idleWalkRun = glm::mix(d_idleWalkRun, target, smoothingFactor(10.0f, dt));
    d_air =
        glm::mix(d_air, grounded() ? 0.0f : 1.0f, smoothingFactor(grounded() ? 14.0f : 8.0f, dt));

    // Play cycles faster when moving faster, so the feet roughly match the ground speed.
    d_idleTime += dt;
    d_walkTime += dt * std::clamp(speed / 2.2f, 0.7f, 2.0f);
    d_runTime += dt * std::clamp(speed / 6.0f, 0.7f, 1.8f);

    auto sample = [&](int clip, float time, Pose &pose)
    {
        pose = d_model.restPose;
        if (clip < 0)
            return;
        AnimationClip const &c = d_model.clips[static_cast<size_t>(clip)];
        sampleClip(c, c.duration > 0.0f ? std::fmod(time, c.duration) : 0.0f, pose);
    };

    sample(d_idleClip, d_idleTime, d_poseA);
    sample(d_walkClip, d_walkTime, d_poseB);
    sample(d_runClip, d_runTime, d_poseC);
    if (d_idleWalkRun < 1.0f)
        blendPoses(d_poseA, d_poseB, d_idleWalkRun, d_blended);
    else
        blendPoses(d_poseB, d_poseC, d_idleWalkRun - 1.0f, d_blended);

    if (d_air > 0.01f and d_jumpClip >= 0)
    {
        float const duration = d_model.clips[static_cast<size_t>(d_jumpClip)].duration;
        // Hold the airborne part of the jump clip while in the air.
        float const jumpClipTime =
            std::clamp(0.25f * duration + d_jumpTime * 0.8f, 0.0f, 0.6f * duration);
        sample(d_jumpClip, jumpClipTime, d_poseD);
        d_poseA = d_blended;
        blendPoses(d_poseA, d_poseD, d_air, d_blended);
    }

    computePalette(d_model, d_blended, d_palette);
}

glm::vec3 Player::position() const
{
    return toGlm(JPH::Vec3(d_character->GetPosition()));
}

glm::vec3 Player::velocity() const
{
    return toGlm(d_character->GetLinearVelocity());
}

float Player::horizontalSpeed() const
{
    glm::vec3 const v = velocity();
    return std::sqrt(v.x * v.x + v.z * v.z);
}

bool Player::grounded() const
{
    return d_character->GetGroundState() == JPH::CharacterVirtual::EGroundState::OnGround;
}

glm::mat4 Player::modelMatrix() const
{
    return glm::translate(glm::mat4(1.0f), position()) *
        glm::rotate(glm::mat4(1.0f), d_facingYaw, {0, 1, 0}) * d_model.rootFix;
}

void Player::teleport(glm::vec3 position)
{
    d_character->SetPosition(JPH::RVec3(toJolt(position)));
    d_character->SetLinearVelocity(JPH::Vec3::sZero());
}

} // namespace grphx
