#pragma once

#include "anim/animation.hpp"
#include "anim/motion_matching.hpp"
#include "anim/retarget.hpp"
#include "anim/spring_bones.hpp"
#include "physics/physics.hpp"
#include "scene/camera.hpp"

#include <Jolt/Physics/Character/CharacterVirtual.h>

#include <glm/glm.hpp>

#include <optional>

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
    SecondaryMotionStrength secondaryMotion;
    float                   runSpeed = 8.0f;
    float                   sprintSpeed = 13.0f;
    float                   maxSpeed = 32.0f;
    // how quickly speed reaches the target (1/s)
    float groundAcceleration = 18.0f;
    // how quickly extra speed (after a slide) bleeds off (1/s)
    float groundDeceleration = 2.0f;
    // how quickly the player stops without input (1/s)
    float groundBraking = 12.0f;
    // how quickly running turns; turning keeps the speed (1/s)
    float turnGrip = 12.0f;
    // steering in the air (m/s^2); never brakes the speed
    float airControl = 16.0f;
    // how fast the character rotates to face its movement
    float turnSpeed = 14.0f;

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

    // Walls: run along them, jump off them, slide down them
    float wallRunMinSpeed = 6.0f;  // along the wall, to start a wall run
    float wallRunMinHeight = 0.8f; // above the ground: brushing a wall on foot doesn't count
    float wallRunDuration = 1.5f;  // longest wall run (s)
    float wallRunLift = 4.0f;      // upward speed when a wall run starts
    float wallRunGravity = 0.2f;   // share of gravity during a wall run: a long, flat arc
    float wallJumpPush = 7.5f;     // speed away from the wall
    float wallJumpSpeed = 10.0f;   // speed upwards
    float wallJumpGrace = 0.15f;   // a wall jump still works this long after leaving the wall
    float wallSlideSpeed = 3.0f;   // fastest fall while pressing into a wall
};

// The playable character: a Jolt "virtual character" (capsule) for movement + an animated model.
class Player
{
    Physics            &d_physics;
    SkinnedModel const &d_model; // the mannequin: animations are made for it
    MotionMatching      d_motion;
    glm::vec2           d_motionIntent{0.0f};
    // first person: moving sideways or backwards strafes
    bool                             d_faceCamera = false;
    SkinnedModel const              *d_shown = nullptr;    // another character shown instead
    Retarget const                  *d_retarget = nullptr; // mannequin poses -> d_shown
    JPH::Ref<JPH::CharacterVirtual>  d_character;
    PlayerTuning                     d_tuning;

    glm::vec3 d_previousPosition{0.0f};
    float     d_facingYaw = 0.0f;     // radians; the model faces +Z rotated by this
    float     d_flightPhase = 0.08f;
    bool      d_sliding = false;
    float     d_slideCooldown = 0.0f; // time until a slide can boost again
    float     d_coyote = 0.0f;        // time left to jump after leaving the ground
    float     d_jumpBuffered = 0.0f;  // time left for a jump pressed before landing
    int       d_airJumpsLeft = 0;
    bool      d_jumpRising = false;   // rising from a jump that is still held
    float     d_squash = 0.0f;        // squash (< 0) and stretch (> 0) of the model, a spring
    float     d_squashVelocity = 0.0f;
    bool      d_wasGrounded = true;
    float     d_fallSpeed = 0.0f;     // downward speed before landing

    glm::vec3 d_wallNormal{0.0f};    // the wall last touched, pointing away from it
    float     d_wallGrace = 0.0f;    // time left to jump off that wall
    bool      d_wallRunning = false;
    float     d_wallRunTime = 0.0f;
    bool      d_wallSliding = false;
    glm::vec3 d_usedWall{0.0f};      // run along or jumped off last: counts again after landing
    glm::vec3 d_lean{0.0f};          // smoothed wall normal while wall running (model and camera)
    glm::vec3 d_wallClearance{0.0f}; // model offset away from a wall it slides down (smoothed)

    int                    d_idleClip = -1;
    int                    d_walkClip = -1;
    int                    d_jogClip = -1;
    int                    d_runClip = -1;
    int                    d_jumpClip = -1;
    int                    d_landClip = -1;
    float                  d_landTime = 0.0f;
    float                  d_landWeight = 0.0f;
    int                    d_slideClip = -1;
    float                  d_idleTime = 0.0f;
    float                  d_gaitPhase = 0.25f;
    float                  d_animationYaw = 0.0f;
    float                  d_turnLean = 0.0f;
    float                  d_nextGlance = 0.0f;
    float                  d_glance = 0.0f;
    float                  d_gazeYaw = 0.0f;
    float                  d_relaxed = 0.0f;
    float                  d_blink = 0.0f;
    float                  d_nextBlink = 2.4f;
    float                  d_gaitSpeed = 0.0f; // smoothed ground speed the gaits are blended by
    float                  d_air = 0.0f;       // animation blend towards the jump pose
    float                  d_slide = 0.0f;     // animation blend towards the slide pose
    Pose                   d_poseA;
    Pose                   d_poseB;
    Pose                   d_poseC;
    Pose                   d_poseD;
    Pose                   d_blended;
    SpringBones            d_springBones;
    glm::vec2              d_tissueOffset{0.0f};
    glm::vec2              d_tissueVelocity{0.0f};
    glm::vec2              d_lastLegHeight{0.0f};
    glm::vec2              d_lastLegSpeed{0.0f};
    bool                   d_legHistory = false;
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
        glm::vec3 renderPosition(float fraction) const
        {
            return glm::mix(d_previousPosition, position(), fraction);
        }
        glm::vec3 velocity() const;
        float horizontalSpeed() const;
        bool grounded() const;
        bool sliding() const { return d_sliding; }
        bool wallRunning() const { return d_wallRunning; }
        // Points away from the wall while wall running (length up to 1, smoothed): the model
        // and the camera tilt away from the wall.
        glm::vec3 wallLean() const { return d_lean; }
        // 0..1, smoothed: how far into the slide pose (the camera lowers with it).
        float slideAmount() const { return d_slide; }
        glm::mat4 modelMatrix() const;
        glm::vec2 tissueOffset() const
        {
            return d_tissueOffset * d_tuning.secondaryMotion.lowerBody;
        }
        float relaxed() const { return d_relaxed; }
        float blink() const { return d_blink; }
        std::vector<glm::mat4> const &jointMatrices() const { return d_palette; }

        PlayerTuning &tuning() { return d_tuning; }
        PlayerTuning const &tuning() const { return d_tuning; }

    private:
        void updateLegTissue(Pose const &pose, float dt);
        // Idle, walk, jog and run into d_blended, in step, each as fast as it covers ground.
        void blendGaits(float speed, float dt);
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
        // Wall running and sliding: adjusts this frame's velocity before jumps and gravity.
        void
        updateWall(glm::vec3 &horizontal, float &vertical, glm::vec3 wish, bool onGround, float dt);
        // The nearest wall beside or ahead of the player, as its normal (horizontal, unit).
        std::optional<glm::vec3> findWall(glm::vec3 horizontal, glm::vec3 wish) const;
        float heightAboveGround() const;
};

} // namespace grphx
