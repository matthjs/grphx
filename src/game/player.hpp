#pragma once

#include "anim/animation.hpp"
#include "anim/emote_fit.hpp"
#include "anim/emote_manifest.hpp"
#include "anim/inertializer.hpp"
#include "anim/motion_matching.hpp"
#include "anim/retarget.hpp"
#include "anim/secondary_animation.hpp"
#include "anim/soft_tissue_shape.hpp"
#include "physics/physics.hpp"

#include <Jolt/Physics/Character/CharacterVirtual.h>

#include <glm/glm.hpp>

#include <array>
#include <optional>
#include <string>
#include <vector>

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

// The newer animation methods, each switchable back to the simpler one it replaced, to compare
// them or where the newer one looks worse on a model.
struct AnimationMethods
{
    bool inertialization = true; // emote switches; off: a crossfade
    bool footPlacement = false;  // feet on uneven ground, held where they landed (still a little
                                // unsteady on slopes; switch on under Customize)
    bool bodyReach = true;     // hips and spine move for emote contacts a limb cannot reach
    bool strideWarping = true; // longer or shorter steps for the speed; off: faster legs

    static AnimationMethods simple() { return {false, false, false, false}; }
    bool operator==(AnimationMethods const &) const = default;
};

// Steering in the air, split by where the input points relative to the velocity: sideways turns
// without losing speed, forwards speeds up to the running speed, backwards brakes.
// `upgraded` is the stronger set, for an air control upgrade.
struct AirControl
{
    float turnRate = 360.0f;    // degrees per second at sprint speed
    float turnFalloff = 0.25f;  // 0: as fast at any speed; 1: turning slows in step with speed
    float acceleration = 45.0f; // towards the running speed (m/s^2); never beyond it
    float brake = 35.0f;        // pulling back (m/s^2)
    float brakeAngle = 120.0f;  // degrees from the velocity where input starts to brake
    float redirectTime = 0.15f; // after a double jump or wall jump: turning is stronger
    float redirectTurn = 2.0f;  // how much stronger

    static AirControl upgraded()
    {
        return {.turnRate = 720.0f, .turnFalloff = 0.1f, .acceleration = 70.0f, .brake = 60.0f};
    }
};

// Surfing, as on CS surf maps: riding a face too steep to stand on without losing speed.
// Gravity pulls down the face; pressing into the ramp pushes back up it.
struct SurfControl
{
    float minSteepness = 50.0f; // degrees: anything flatter can be stood on
    float maxSteepness = 68.0f; // degrees: anything steeper is a wall (wall runs)
    float steer = 90.0f;        // acceleration along the face towards the input (m/s^2)
    float holdSpeed = 2.5f;     // the input adds speed only up to this much along itself (m/s)
    float gravity = 1.0f;       // share of the player's gravity
};

// Gameplay feel. All of it is tweakable live in dev mode.
struct PlayerTuning
{
    AnimationMethods        methods;
    GarmentMotion           garments = GarmentMotion::Springs;
    SecondaryMotionStrength secondaryMotion;
    SoftTissueSettings      softTissue;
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
    // steering in the air; AirControl::upgraded() for the upgrade
    AirControl air;
    // riding ramps too steep to stand on
    SurfControl surf;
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

    // Ledges: caught in the air when moving towards them
    float hangReach = 2.2f;      // highest ledge above the feet the hands catch
    float mantleHeight = 1.2f;   // ledges up to this high are vaulted onto without hanging
    float climbDuration = 0.55f; // pulling up from hanging
    float mantleDuration = 0.3f; // vaulting onto a low ledge
    float shimmySpeed = 1.6f;    // sideways while hanging
};

// The top edge of a wall the player can hang from or climb onto.
struct Ledge
{
    glm::vec3 edge{0.0f};    // on the edge, straight in front of the player
    glm::vec3 normal{0.0f};  // horizontal, pointing away from the wall
    float     height = 0.0f; // of the top, above the player's feet
};

// A hand on a ledge: planted where it grips, or moving hand over hand to a new grip.
struct Grip
{
    glm::vec3 at{0.0f};    // the grip, on the edge
    glm::vec3 from{0.0f};  // where a moving hand let go
    glm::vec3 to{0.0f};    // where it will plant on the edge
    float     step = 1.0f; // 0..1 through a move, 1 when planted
};

// A foot held where it landed while the animation keeps it on the ground (see Player::lockFoot).
struct FootLock
{
    glm::vec3 at{0.0f};     // in the world
    glm::vec3 last{0.0f};   // the animated ball of the foot last frame, for its speed
    float     blend = 0.0f; // 0..1 through taking hold; its smoothstep is the lock's weight
    float     weight = 0.0f;
    bool      held = false;
    bool      seen = false; // `last` is set
};

enum class LedgeMove
{
    None,
    Hanging,
    Climbing, // pulling up or vaulting onto the top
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
    float     d_facingYaw = 0.0f; // radians; the model faces +Z rotated by this
    float     d_flightPhase = 0.08f;
    bool      d_sliding = false;
    bool      d_surfing = false; // on a face too steep to stand on (SurfControl)
    glm::vec3 d_surfNormal{0.0f, 1.0f, 0.0f}; // the face surfed last
    float     d_surfGrace = 0.0f; // time left to keep surfing without contact
    float     d_surfCooldown = 0.0f; // after jumping off: time before surfing can start again
    float     d_slideCooldown = 0.0f; // time until a slide can boost again
    float     d_coyote = 0.0f; // time left to jump after leaving the ground
    float     d_jumpBuffered = 0.0f; // time left for a jump pressed before landing
    int       d_airJumpsLeft = 0;
    float     d_redirect = 0.0f; // time left of stronger air turning after a jump in the air
    bool      d_jumpRising = false; // rising from a jump that is still held
    float     d_squash = 0.0f; // squash (< 0) and stretch (> 0) of the model, a spring
    float     d_squashVelocity = 0.0f;
    bool      d_wasGrounded = true;
    float     d_fallSpeed = 0.0f; // downward speed before landing

    glm::vec3 d_wallNormal{0.0f};    // the wall last touched, pointing away from it
    float     d_wallGrace = 0.0f;    // time left to jump off that wall
    bool      d_wallRunning = false;
    float     d_wallRunTime = 0.0f;
    bool      d_wallSliding = false;
    glm::vec3 d_usedWall{0.0f};      // run along or jumped off last: counts again after landing
    glm::vec3 d_lean{0.0f};          // smoothed wall normal while wall running (model and camera)
    glm::vec3 d_wallClearance{0.0f}; // model offset away from a wall it slides down (smoothed)

    LedgeMove              d_ledgeMove = LedgeMove::None;
    Ledge                  d_ledge;
    glm::vec3              d_climbFrom{0.0f};
    glm::vec3              d_climbTo{0.0f};
    float                  d_climbTime = 0.0f;      // 0..1 through the climb
    float                  d_climbDuration = 0.0f;
    float                  d_climbExitSpeed = 0.0f; // forward speed once on top
    float                  d_ledgeCooldown = 0.0f;  // after letting go: no grabbing straight away
    float                  d_reach = 0.0f;          // animation blend of the hands onto the ledge
    float                  d_hangDepth = 1.9f;      // feet below a ledge hung from
    std::vector<glm::mat4> d_nodes;                 // node transforms, for swaying from the hands
    std::array<Grip, 2>    d_grips;                 // left hand, right hand

    int                  d_idleClip = -1;
    int                  d_walkClip = -1;
    int                  d_jogClip = -1;
    int                  d_runClip = -1;
    int                  d_jumpClip = -1;
    int                  d_landClip = -1;
    float                d_landTime = 0.0f;
    float                d_landWeight = 0.0f;
    int                  d_slideClip = -1;
    float                d_idleTime = 0.0f;
    float                d_gaitPhase = 0.25f;
    float                d_animationYaw = 0.0f;
    float                d_turnLean = 0.0f;
    float                d_nextGlance = 0.0f;
    float                d_glance = 0.0f;
    float                d_gazeYaw = 0.0f;
    float                d_relaxed = 0.0f;
    float                d_blink = 0.0f;
    float                d_mouth = 0.0f;       // open mouth, while talking
    int                  d_emoteClip = -1;     // the emote playing or fading out
    bool                 d_emoting = false;    // false: the emote fades out
    Emote                d_emote;              // how it plays
    float                d_emoteTime = 0.0f;
    std::optional<float> d_emoteFrozen;        // the emote stands still at this time
    float                d_emoteWeight = 0.0f; // animation blend towards the emote
    float                d_nextBlink = 2.4f;
    float                d_gaitSpeed = 0.0f;   // smoothed ground speed the gaits are blended by
    float                d_strideScale = 1.0f; // stride length against the gaits' own
    // Walk, jog and run: the ground speed at which the shown character's planted foot stays
    // still (its own legs, not the mannequin's), metres per second.
    std::array<float, 3> d_gaitGround{};
    // Per gait and foot: planted or not at each of kGaitSamples phases (contact curves).
    std::array<std::array<std::vector<bool>, 2>, 3> d_gaitContact;
    std::array<int, 2>                              d_gaitPair{-1, -1}; // gaits blended now
    float                                           d_gaitBetween = 0.0f; // from first to second
    float                                           d_gaitShare = 0.0f; // gaits against idle
    std::array<int, 2>                              d_balls{-1, -1}; // toes or feet, shown model
    // share of the pose from motion matching
    float d_matched = 0.0f;
    // animation blend towards the jump pose
    float d_air = 0.0f;
    // animation blend towards the slide pose
    float              d_slide = 0.0f;
    Pose               d_poseA;
    Pose               d_poseB;
    Pose               d_poseC;
    Pose               d_poseD;
    Pose               d_blended;
    SecondaryAnimation d_secondary;
    // smooths switches into and out of emotes
    Inertializer d_inertializer;
    // the emote clip in last frame's pose
    int d_posedEmote = -1;
    // half-life of a switch this frame, 0 if none
    float d_switch = 0.0f;
    float d_offGround = 0.0f; // seconds without footing
    // Foot placement: each foot's ground height relative to the capsule's, and its normal.
    std::array<float, 2>     d_footOffset{};
    std::array<glm::vec3, 2> d_footNormal{glm::vec3(0, 1, 0), glm::vec3(0, 1, 0)};
    std::array<FootLock, 2>  d_footLock{};
    AnimationMethods         d_methodsShown;            // last frame's: a change is a cut
    bool                     d_settleSecondary = false; // a cut: let hair and garments settle
    // emote contacts and tweaks for the shown character
    EmoteFit const         *d_emoteFit = nullptr;
    glm::vec2               d_tissueOffset{0.0f};
    glm::vec2               d_tissueVelocity{0.0f};
    glm::vec2               d_lastLegHeight{0.0f};
    glm::vec2               d_lastLegSpeed{0.0f};
    bool                    d_legHistory = false;
    std::vector<glm::mat4>  d_palette;

    public:
        Player(Physics &physics, SkinnedModel const &model, glm::vec3 spawnPosition);
        ~Player();

        // Moves the character. `cameraYaw` makes input relative to where the camera looks.
        // Momentum carries over: slides keep their speed, jumps keep the horizontal speed, and
        // air control turns without losing speed.
        void update(
            float deltaSeconds, PlayerInput const &input, float cameraYawDegrees, bool faceCamera);
        // Advances animations and computes this frame's skinning matrices.
        void animate(float deltaSeconds);
        void teleport(glm::vec3 position);
        // Shows another character, animated through `retarget`; nullptr shows the mannequin.
        // The character shown, how the mannequin's motion maps onto it, and how emotes fit its
        // build; null for the mannequin itself.
        void
        setAppearance(SkinnedModel const *model, Retarget const *retarget, EmoteFit const *fit);
        // Plays an emote while standing. Moving, jumping or sliding ends it.
        void playEmote(Emote const &emote);
        void stopEmote() { d_emoting = false; }
        // A one-shot emote that has finished and continues with another: that emote's name.
        std::optional<std::string> emoteFollowUp() const;
        // Holds the emote at this time instead of playing it (contact sheets); nullopt plays on.
        // Holds the emote at `seconds` (none: lets it play). A new moment is a cut: spring bones
        // and cloth start from rest there instead of swinging over from the last one.
        void freezeEmote(std::optional<float> seconds);
        // Length of the emote playing, 0 if none; and how far it has blended in (0..1).
        float emoteDuration() const;
        float emoteWeight() const { return d_emoteWeight; }
        // The emote shows at full weight and the switch into it has settled.
        bool emoteSettled() const;
        Emote const &emote() const { return d_emote; }

        glm::vec3 position() const;
        glm::vec3 renderPosition(float fraction) const
        {
            return glm::mix(d_previousPosition, position(), fraction);
        }
        glm::vec3 velocity() const;
        float horizontalSpeed() const;
        bool grounded() const;
        bool sliding() const { return d_sliding; }
        bool surfing() const { return d_surfing; }
        bool wallRunning() const { return d_wallRunning; }
        bool onLedge() const { return d_ledgeMove != LedgeMove::None; }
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
        float mouth() const { return d_mouth; }
        std::vector<glm::mat4> const &jointMatrices() const { return d_palette; }
        // Whether the shown character has a size shape for this soft tissue.
        bool hasSoftTissue(SoftTissue part) const;
        // How much of each soft tissue size shape to add (upper, lower), from the tuning.
        glm::vec2 tissueSize() const;

        PlayerTuning &tuning() { return d_tuning; }
        PlayerTuning const &tuning() const { return d_tuning; }

    private:
        void updateLegTissue(Pose const &pose, float dt);
        // Blends the emote over d_blended and sets the face it shows.
        void blendEmote(float dt);
        // The pose switches to another motion this frame (a jump, landing or slide): the
        // inertializer smooths it, settling with `halfLife`.
        void switchMotion(float halfLife);
        // Starts an inertialized switch when the motion or the emote in the pose changes, and
        // applies it.
        void inertialize(Pose &pose, float dt);
        // The ground velocity a gliding emote moves the player at (backwards), else zero.
        glm::vec3 glideVelocity() const;
        // Idle, walk, jog and run into d_blended, in step, each as fast as it covers ground.
        void blendGaits(float speed, float dt);
        glm::vec3 walkVelocity(glm::vec3 horizontal, glm::vec3 desired, float dt) const;
        glm::vec3 slideVelocity(
            glm::vec3 horizontal, glm::vec3 wish, glm::vec3 slopeAcceleration, float dt) const;
        glm::vec3 airVelocity(glm::vec3 horizontal, glm::vec3 desired, float dt) const;
        // Turns towards the movement direction (or the camera's in first person).
        void turn(glm::vec3 horizontal, glm::vec3 camForward, bool faceCamera, float dt);
        // Whether a face with this normal is surfed: too steep to stand on, not yet a wall.
        bool surfable(glm::vec3 normal) const;
        // The velocity riding the face with `normal`: gravity along it, steering within it.
        glm::vec3 surfVelocity(
            glm::vec3 velocity,
            glm::vec3 wish,
            glm::vec3 normal,
            glm::vec3 gravity,
            float dt) const;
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
        // Moves the capsule by its current velocity, colliding with the world.
        void moveCharacter(float dt);
        // Hanging, shimmying, climbing and vaulting. Returns true when it moved the player this
        // frame, so the usual movement is skipped.
        bool updateLedge(PlayerInput const &input, glm::vec3 wish, float dt);
        bool grabLedge(glm::vec3 wish);
        void startClimb(float duration, float exitSpeed);
        void faceWall(float dt);
        // Sizes the hang to the shown character's reach.
        void measureReach();
        // Fills d_gaitGround from the gaits on the shown character.
        void measureGaits();
        // A ledge ahead of feet at `feet`, within reach of the hands.
        std::optional<Ledge> findLedge(glm::vec3 feet, glm::vec3 forward) const;
        // Blends the body into the current ledge action before retargeting.
        void animateLedge(float dt);
        // Puts the hands on the ledge using the visible character's arm lengths.
        void reachForLedge(Pose &pose, SkinnedModel const &model);
        // Puts the feet on uneven ground (slopes, steps, rocks): the hips drop so the lower
        // foot reaches, each leg bends to its ground and the planted foot tilts with it and
        // stays where it landed.
        void plantFeet(Pose &pose, SkinnedModel const &model, float dt);
        // Stride warping: the feet reach d_strideScale times as far along the travel direction
        // (from the hips) as the gait has them, so the ground speed is covered without the legs
        // cycling faster; the hips drop where a leg would not reach.
        void warpStride(Pose &pose, SkinnedModel const &model);
        // `ball`: the ball of the foot (toes joint) in the world, which a planted foot pivots on;
        // `planted`: whether the gait has this foot on the ground now (its contact curve), or
        // nullopt outside the gaits (then height and speed tell).
        glm::vec3 lockFoot(
            size_t side,
            glm::vec3 const &ball,
            float lift,
            float weight,
            std::optional<bool> planted,
            float dt);
        // The contact curve of the gaits playing, for foot `side`; nullopt outside the gaits.
        std::optional<bool> gaitPlanted(size_t side) const;
        void plantHands();
        // Shimmying moves one hand at a time: the leading hand reaches ahead, then the other
        // follows.
        void moveHands(float dt);
        // The body swings under the hand that holds on while the other one moves. `forward`: the
        // character's forward in the rig's skeleton space.
        void swayFromHands(glm::vec3 forward);
        // Where a hand is drawn: its grip, lifted off the edge while moving.
        glm::vec3 handPosition(size_t hand) const;
};

} // namespace grphx
