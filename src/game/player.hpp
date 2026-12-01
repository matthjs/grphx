#pragma once

#include "anim/animation.hpp"
#include "anim/retarget.hpp"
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
    bool      slide = false;       // held
    bool      jumpPressed = false; // true only on the frame the button went down
    bool      jumpHeld = false;    // still held: releasing early makes a shorter jump
};

// Gameplay feel. All of it is tweakable live in dev mode.
struct PlayerTuning
{
    float runSpeed = 8.0f;
    float sprintSpeed = 13.0f;
    float maxSpeed = 32.0f;
    float groundAcceleration = 18.0f; // how quickly speed reaches the target (1/s)
    float groundDeceleration = 2.0f;  // how quickly extra speed (after a slide) bleeds off (1/s)
    float groundBraking = 12.0f;      // how quickly the player stops without input (1/s)
    float turnGrip = 12.0f;           // how quickly running turns; turning keeps the speed (1/s)
    float airControl = 16.0f;         // steering in the air (m/s^2); never brakes the speed
    float turnSpeed = 14.0f;          // how fast the character rotates to face its movement

    float jumpSpeed = 10.5f;
    float gravityScale = 2.4f;   // > 1 makes jumps snappier
    float fallGravity = 1.5f;    // extra gravity while falling: quick up, quicker down
    float apexGravity = 0.55f;   // gravity near the top of a held jump: a little hang time
    float jumpCut = 0.45f;       // vertical speed kept when jump is released while rising
    float doubleJumpSpeed = 9.0f;
    int   airJumps = 1;          // jumps allowed in the air
    float coyoteTime = 0.12f;    // a jump still counts this long after running off a ledge
    float jumpBuffer = 0.12f;    // a jump pressed this long before landing still happens
    float slideJumpBoost = 2.0f; // extra forward speed when jumping out of a slide

    float slideMinSpeed = 4.0f;  // needed to start a slide
    float slideBoost = 2.5f;     // extra speed when a slide starts (at most once per second)
    float slideFriction = 0.3f;  // fraction of speed lost per second on flat ground
    float slideGravity = 1.2f;   // how strongly slopes speed up (or slow down) a slide
    float slideSteering = 1.5f;  // how quickly a slide turns towards the input direction (1/s)
    float slideStopSpeed = 2.5f; // a slide ends below this speed
};

// The playable character: a Jolt "virtual character" (capsule) for movement + an animated model.
class Player
{
    Physics                         &d_physics;
    SkinnedModel const              &d_model; // the mannequin: animations are made for it
    SkinnedModel const              *d_shown = nullptr; // another character shown instead
    Retarget const                  *d_retarget = nullptr; // mannequin poses -> d_shown
    JPH::Ref<JPH::CharacterVirtual>  d_character;
    PlayerTuning                     d_tuning;

    float d_facingYaw = 0.0f;     // radians; the model faces +Z rotated by this
    float d_jumpTime = 100.0f;
    bool  d_sliding = false;
    float d_slideCooldown = 0.0f; // time until a slide can boost again
    float d_coyote = 0.0f;        // time left to jump after leaving the ground
    float d_jumpBuffered = 0.0f;  // time left for a jump pressed before landing
    int   d_airJumpsLeft = 0;
    bool  d_jumpRising = false;   // rising from a jump that is still held
    float d_squash = 0.0f;        // squash (< 0) and stretch (> 0) of the model, a spring
    float d_squashVelocity = 0.0f;
    bool  d_wasGrounded = true;
    float d_fallSpeed = 0.0f;     // downward speed before landing

    int                    d_idleClip = -1;
    int                    d_walkClip = -1;
    int                    d_runClip = -1;
    int                    d_jumpClip = -1;
    int                    d_slideClip = -1;
    float                  d_idleTime = 0.0f;
    float                  d_walkTime = 0.0f;
    float                  d_runTime = 0.0f;
    float                  d_idleWalkRun = 0.0f; // animation blend: 0 = idle, 1 = walk, 2 = run
    float                  d_air = 0.0f;         // animation blend towards the jump pose
    float                  d_slide = 0.0f;       // animation blend towards the slide pose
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
        // Momentum carries over: slides keep their speed, jumps keep the horizontal speed, and
        // air control steers without braking.
        void update(
            float deltaSeconds, PlayerInput const &input, float cameraYawDegrees, bool faceCamera);
        // Advances animations and computes this frame's skinning matrices.
        void animate(float deltaSeconds);
        void teleport(glm::vec3 position);
        // Shows another character, animated through `retarget`; nullptr shows the mannequin.
        void setAppearance(SkinnedModel const *model, Retarget const *retarget);

        glm::vec3 position() const;
        glm::vec3 velocity() const;
        float horizontalSpeed() const;
        bool grounded() const;
        bool sliding() const { return d_sliding; }
        // 0..1, smoothed: how far into the slide pose (the camera lowers with it).
        float slideAmount() const { return d_slide; }
        glm::mat4 modelMatrix() const;
        std::vector<glm::mat4> const &jointMatrices() const { return d_palette; }

        PlayerTuning &tuning() { return d_tuning; }
        PlayerTuning const &tuning() const { return d_tuning; }

    private:
        glm::vec3 walkVelocity(glm::vec3 horizontal, glm::vec3 desired, float dt) const;
        glm::vec3 slideVelocity(
            glm::vec3 horizontal, glm::vec3 wish, glm::vec3 slopeAcceleration, float dt) const;
        glm::vec3 airVelocity(glm::vec3 horizontal, glm::vec3 desired, float dt) const;
        // Jumps, double jumps and gravity. `velocity` is relative to the ground under the player.
        glm::vec3 jumpVelocity(
            glm::vec3 velocity,
            glm::vec3 wish,
            glm::vec3 desired,
            PlayerInput const &input,
            bool standing,
            float dt);
        void updateSquash(bool onGround, float verticalSpeed, float dt);
};

} // namespace grphx
