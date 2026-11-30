#include "game/player.hpp"

#include <Jolt/Physics/Collision/Shape/CapsuleShape.h>
#include <Jolt/Physics/Collision/Shape/RotatedTranslatedShape.h>

#include <glm/gtc/constants.hpp>
#include <glm/gtc/matrix_transform.hpp>

#include <algorithm>
#include <cmath>

namespace grphx {

namespace {

constexpr float kCapsuleRadius = 0.35f;
constexpr float kCapsuleHalfHeight = 0.55f; // cylinder part; total height = 2 * (0.55 + 0.35) = 1.8 m

// Frame-rate independent smoothing factor: fraction to move towards the target this frame.
float smoothing(float rate, float dt) { return 1.0f - std::exp(-rate * dt); }

float wrapAngle(float a) {
    while (a > glm::pi<float>()) a -= glm::two_pi<float>();
    while (a < -glm::pi<float>()) a += glm::two_pi<float>();
    return a;
}

} // namespace

Player::Player(Physics& physics, const SkinnedModel& model, glm::vec3 spawnPosition)
    : physics_(physics), model_(model) {
    JPH::Ref<JPH::CharacterVirtualSettings> settings = new JPH::CharacterVirtualSettings();
    settings->mMaxSlopeAngle = JPH::DegreesToRadians(50.0f);
    settings->mMass = 70.0f;
    settings->mMaxStrength = 400.0f; // how hard the player can push crates
    settings->mCharacterPadding = 0.02f;
    settings->mPenetrationRecoverySpeed = 1.0f;
    settings->mPredictiveContactDistance = 0.1f;
    settings->mBackFaceMode = JPH::EBackFaceMode::CollideWithBackFaces;
    // Capsule shifted up so the character's position is at its feet.
    settings->mShape = JPH::RotatedTranslatedShapeSettings(JPH::Vec3(0, kCapsuleHalfHeight + kCapsuleRadius, 0),
                                                           JPH::Quat::sIdentity(),
                                                           new JPH::CapsuleShape(kCapsuleHalfHeight, kCapsuleRadius))
                           .Create()
                           .Get();
    settings->mSupportingVolume = JPH::Plane(JPH::Vec3::sAxisY(), -kCapsuleRadius);

    character_ = new JPH::CharacterVirtual(settings, JPH::RVec3(toJolt(spawnPosition)), JPH::Quat::sIdentity(), 0,
                                           &physics.system());

    idleClip_ = model.findClip("Idle");
    walkClip_ = model.findClip("Walking");
    runClip_ = model.findClip("Running");
    jumpClip_ = model.findClip("Jump");
    animate(0.0f);
}

Player::~Player() = default;

void Player::update(float dt, const PlayerInput& input, float cameraYawDegrees, bool faceCamera) {
    if (dt <= 0.0f)
        return;

    // Input direction relative to the camera, flattened onto the ground plane.
    const glm::vec3 camForward = directionFromAngles(cameraYawDegrees, 0.0f);
    const glm::vec3 camRight = glm::normalize(glm::cross(camForward, glm::vec3(0, 1, 0)));
    glm::vec3 wish = camForward * input.move.y + camRight * input.move.x;
    if (glm::length(wish) > 1.0f)
        wish = glm::normalize(wish);
    desiredVelocity_ = wish * (input.sprint ? tuning.sprintSpeed : tuning.runSpeed);

    character_->UpdateGroundVelocity();
    const JPH::Vec3 current = character_->GetLinearVelocity();
    const JPH::Vec3 groundVelocity = character_->GetGroundVelocity();
    const bool onGround = character_->GetGroundState() == JPH::CharacterVirtual::EGroundState::OnGround;

    // Horizontal: ease towards the desired velocity (less control in the air).
    glm::vec3 horizontal(current.GetX(), 0.0f, current.GetZ());
    const float acceleration = onGround ? tuning.groundAcceleration : tuning.airAcceleration;
    horizontal = glm::mix(horizontal, desiredVelocity_, smoothing(acceleration, dt));

    // Vertical: stick to the ground, jump, or keep falling.
    const JPH::Vec3 gravity = physics_.system().GetGravity() * tuning.gravityScale;
    JPH::Vec3 velocity;
    if (onGround && current.GetY() - groundVelocity.GetY() < 0.1f) {
        velocity = groundVelocity;
        if (input.jumpPressed) {
            velocity += JPH::Vec3(0, tuning.jumpSpeed, 0);
            jumpTime_ = 0.0f;
        }
    } else {
        velocity = JPH::Vec3(0, current.GetY(), 0);
    }
    velocity += gravity * dt;
    velocity += toJolt(horizontal);
    character_->SetLinearVelocity(velocity);

    JPH::CharacterVirtual::ExtendedUpdateSettings updateSettings;
    character_->ExtendedUpdate(dt, gravity, updateSettings,
                               physics_.system().GetDefaultBroadPhaseLayerFilter(PhysicsLayers::kMoving),
                               physics_.system().GetDefaultLayerFilter(PhysicsLayers::kMoving), {}, {},
                               physics_.tempAllocator());

    // Turn to face the movement direction (or the camera direction in first person).
    float targetYaw = facingYaw_;
    if (faceCamera)
        targetYaw = std::atan2(camForward.x, camForward.z);
    else if (glm::length(horizontal) > 0.5f)
        targetYaw = std::atan2(horizontal.x, horizontal.z);
    facingYaw_ = wrapAngle(facingYaw_ + wrapAngle(targetYaw - facingYaw_) * smoothing(tuning.turnSpeed, dt));

    jumpTime_ += dt;
}

void Player::animate(float dt) {
    const float speed = horizontalSpeed();

    // Blend parameter: 0 = idle, 1 = walk, 2 = run.
    constexpr float kWalkSpeed = 2.0f;
    const float target = speed < kWalkSpeed
                             ? speed / kWalkSpeed
                             : 1.0f + std::clamp((speed - kWalkSpeed) / (tuning.runSpeed - kWalkSpeed), 0.0f, 1.0f);
    animIdleWalkRun = glm::mix(animIdleWalkRun, target, smoothing(10.0f, dt));
    animAir = glm::mix(animAir, grounded() ? 0.0f : 1.0f, smoothing(grounded() ? 14.0f : 8.0f, dt));

    // Play cycles faster when moving faster, so the feet roughly match the ground speed.
    idleTime_ += dt;
    walkTime_ += dt * std::clamp(speed / 2.2f, 0.7f, 2.0f);
    runTime_ += dt * std::clamp(speed / 6.0f, 0.7f, 1.8f);

    auto sample = [&](int clip, float time, Pose& pose) {
        pose = model_.restPose;
        if (clip < 0)
            return;
        const AnimationClip& c = model_.clips[static_cast<size_t>(clip)];
        sampleClip(c, c.duration > 0.0f ? std::fmod(time, c.duration) : 0.0f, pose);
    };

    sample(idleClip_, idleTime_, poseA_);
    sample(walkClip_, walkTime_, poseB_);
    sample(runClip_, runTime_, poseC_);
    if (animIdleWalkRun < 1.0f)
        blendPoses(poseA_, poseB_, animIdleWalkRun, blended_);
    else
        blendPoses(poseB_, poseC_, animIdleWalkRun - 1.0f, blended_);

    if (animAir > 0.01f && jumpClip_ >= 0) {
        const float duration = model_.clips[static_cast<size_t>(jumpClip_)].duration;
        // Hold the airborne part of the jump clip while in the air.
        const float jumpClipTime = std::clamp(0.25f * duration + jumpTime_ * 0.8f, 0.0f, 0.6f * duration);
        sample(jumpClip_, jumpClipTime, poseD_);
        poseA_ = blended_;
        blendPoses(poseA_, poseD_, animAir, blended_);
    }

    computePalette(model_, blended_, palette_);
}

glm::vec3 Player::position() const { return toGlm(JPH::Vec3(character_->GetPosition())); }

glm::vec3 Player::velocity() const { return toGlm(character_->GetLinearVelocity()); }

float Player::horizontalSpeed() const {
    const glm::vec3 v = velocity();
    return std::sqrt(v.x * v.x + v.z * v.z);
}

bool Player::grounded() const {
    return character_->GetGroundState() == JPH::CharacterVirtual::EGroundState::OnGround;
}

glm::mat4 Player::modelMatrix() const {
    return glm::translate(glm::mat4(1.0f), position()) * glm::rotate(glm::mat4(1.0f), facingYaw_, {0, 1, 0}) *
           model_.rootFix;
}

void Player::teleport(glm::vec3 position) {
    character_->SetPosition(JPH::RVec3(toJolt(position)));
    character_->SetLinearVelocity(JPH::Vec3::sZero());
}

// --- Camera ---

void PlayerCamera::look(float mouseDeltaX, float mouseDeltaY) {
    yawDegrees += mouseDeltaX * lookSensitivity;
    pitchDegrees = std::clamp(pitchDegrees - mouseDeltaY * lookSensitivity, -80.0f, 70.0f);
}

void PlayerCamera::update(float dt, const Player& player, const Physics& physics) {
    const glm::vec3 feet = player.position();
    const glm::vec3 target = feet + glm::vec3(0, targetHeight, 0);
    if (!initialized_) {
        smoothedTarget_ = target;
        currentFov_ = fovDegrees;
        initialized_ = true;
    }
    // Follow exactly horizontally, smooth vertically (hides small steps and landings).
    smoothedTarget_ = {target.x, glm::mix(smoothedTarget_.y, target.y, smoothing(12.0f, dt)), target.z};

    const float speedFraction = std::clamp(player.horizontalSpeed() / player.tuning.sprintSpeed, 0.0f, 1.0f);
    currentFov_ = glm::mix(currentFov_, fovDegrees + speedFovBoost * speedFraction * speedFraction, smoothing(4.0f, dt));

    const glm::vec3 forward = directionFromAngles(yawDegrees, pitchDegrees);
    glm::vec3 position;
    if (firstPerson) {
        position = feet + glm::vec3(0, eyeHeight, 0);
    } else {
        // Pull the camera in when something is between it and the player.
        const glm::vec3 desired = smoothedTarget_ - forward * distance;
        const float hit = physics.raycast(smoothedTarget_, desired);
        const float actualDistance = std::max(0.4f, distance * hit - 0.25f);
        position = smoothedTarget_ - forward * actualDistance;
    }
    view_ = {position, glm::lookAt(position, position + forward, glm::vec3(0, 1, 0)), currentFov_, 0.05f};
}

} // namespace grphx
