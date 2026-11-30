#pragma once

#include "anim/animation.hpp"
#include "physics/physics.hpp"
#include "scene/camera.hpp"

#include <Jolt/Physics/Character/CharacterVirtual.h>

#include <glm/glm.hpp>

namespace grphx {

struct PlayerInput {
    glm::vec2 move{0.0f}; // x = right, y = forward, length <= 1
    bool sprint = false;
    bool jumpPressed = false; // true only on the frame the button went down
};

// Gameplay feel. All of it is tweakable live in dev mode.
struct PlayerTuning {
    float runSpeed = 6.5f;
    float sprintSpeed = 11.0f;
    float groundAcceleration = 14.0f; // how quickly velocity reaches the target (1/s)
    float airAcceleration = 3.0f;
    float jumpSpeed = 7.0f;
    float gravityScale = 1.8f;        // > 1 makes jumps feel snappier
    float turnSpeed = 12.0f;          // how fast the character rotates to face its movement
};

// The playable character: a Jolt "virtual character" (capsule) for movement + an animated model.
class Player {
public:
    Player(Physics& physics, const SkinnedModel& model, glm::vec3 spawnPosition);
    ~Player();

    // Moves the character. `cameraYaw` makes input relative to where the camera looks.
    void update(float deltaSeconds, const PlayerInput& input, float cameraYawDegrees, bool faceCamera);
    // Advances animations and computes this frame's skinning matrices.
    void animate(float deltaSeconds);

    glm::vec3 position() const;
    glm::vec3 velocity() const;
    float horizontalSpeed() const;
    bool grounded() const;
    glm::mat4 modelMatrix() const;
    const std::vector<glm::mat4>& jointMatrices() const { return palette_; }

    void teleport(glm::vec3 position);

    PlayerTuning tuning;
    float animIdleWalkRun = 0.0f; // exposed for the dev panel
    float animAir = 0.0f;

private:
    Physics& physics_;
    const SkinnedModel& model_;
    JPH::Ref<JPH::CharacterVirtual> character_;

    float facingYaw_ = 0.0f; // radians, model faces +Z rotated by this
    glm::vec3 desiredVelocity_{0.0f};
    float jumpTime_ = 100.0f;

    // Animation state
    int idleClip_ = -1, walkClip_ = -1, runClip_ = -1, jumpClip_ = -1;
    float idleTime_ = 0.0f, walkTime_ = 0.0f, runTime_ = 0.0f;
    Pose poseA_, poseB_, poseC_, poseD_, blended_;
    std::vector<glm::mat4> palette_;
};

// Third-person orbit camera that follows the player, with a first-person mode.
struct PlayerCamera {
    float yawDegrees = 180.0f;
    float pitchDegrees = -12.0f;
    float distance = 5.0f;
    float targetHeight = 1.45f; // look-at point above the feet
    float eyeHeight = 1.6f;     // first-person camera height
    float fovDegrees = 70.0f;
    float speedFovBoost = 12.0f; // extra FOV at full sprint: sells the speed
    float lookSensitivity = 0.12f;
    bool firstPerson = false;

    void look(float mouseDeltaX, float mouseDeltaY);
    void update(float deltaSeconds, const Player& player, const Physics& physics);
    CameraView cameraView() const { return view_; }

private:
    glm::vec3 smoothedTarget_{0.0f};
    bool initialized_ = false;
    float currentFov_ = 70.0f;
    CameraView view_;
};

} // namespace grphx
