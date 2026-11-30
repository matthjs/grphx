#pragma once

#include "anim/animation.hpp"
#include "physics/physics.hpp"
#include "scene/camera.hpp"

#include <Jolt/Physics/Character/CharacterVirtual.h>

#include <glm/glm.hpp>

namespace grphx
{

struct PlayerInput
{
    glm::vec2 move{0.0f};          // x = right, y = forward, length <= 1
    bool      sprint = false;
    bool      jumpPressed = false; // true only on the frame the button went down
};

// Gameplay feel. All of it is tweakable live in dev mode.
struct PlayerTuning
{
    float runSpeed = 6.5f;
    float sprintSpeed = 11.0f;
    float groundAcceleration = 14.0f; // how quickly velocity reaches the target (1/s)
    float airAcceleration = 3.0f;
    float jumpSpeed = 7.0f;
    float gravityScale = 1.8f;        // > 1 makes jumps feel snappier
    float turnSpeed = 12.0f;          // how fast the character rotates to face its movement
};

// The playable character: a Jolt "virtual character" (capsule) for movement + an animated model.
class Player
{
    Physics                         &d_physics;
    SkinnedModel const              &d_model;
    JPH::Ref<JPH::CharacterVirtual>  d_character;
    PlayerTuning                     d_tuning;

    float     d_facingYaw = 0.0f; // radians; the model faces +Z rotated by this
    glm::vec3 d_desiredVelocity{0.0f};
    float     d_jumpTime = 100.0f;

    int                    d_idleClip = -1;
    int                    d_walkClip = -1;
    int                    d_runClip = -1;
    int                    d_jumpClip = -1;
    float                  d_idleTime = 0.0f;
    float                  d_walkTime = 0.0f;
    float                  d_runTime = 0.0f;
    float                  d_idleWalkRun = 0.0f; // animation blend: 0 = idle, 1 = walk, 2 = run
    float                  d_air = 0.0f;         // animation blend towards the jump pose
    Pose                   d_poseA;
    Pose                   d_poseB;
    Pose                   d_poseC;
    Pose                   d_poseD;
    Pose                   d_blended;
    std::vector<glm::mat4> d_palette;

    public:
        Player(Physics &physics, SkinnedModel const &model, glm::vec3 spawnPosition);
        ~Player();

        // Moves the character. `cameraYaw` makes input relative to where the camera looks.
        void update(
            float deltaSeconds, PlayerInput const &input, float cameraYawDegrees, bool faceCamera);
        // Advances animations and computes this frame's skinning matrices.
        void animate(float deltaSeconds);
        void teleport(glm::vec3 position);

        glm::vec3 position() const;
        glm::vec3 velocity() const;
        float horizontalSpeed() const;
        bool grounded() const;
        glm::mat4 modelMatrix() const;
        std::vector<glm::mat4> const &jointMatrices() const { return d_palette; }

        PlayerTuning &tuning() { return d_tuning; }
        PlayerTuning const &tuning() const { return d_tuning; }
};

} // namespace grphx
