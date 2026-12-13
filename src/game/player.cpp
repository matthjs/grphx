#include "game/player.hpp"

#include "anim/body_colliders.hpp"
#include "anim/character_pose.hpp"
#include "anim/limb_ik.hpp"
#include "core/smoothing.hpp"
#include "scene/camera.hpp"

#include <Jolt/Physics/Collision/Shape/CapsuleShape.h>
#include <Jolt/Physics/Collision/Shape/RotatedTranslatedShape.h>

#include <glm/gtc/constants.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>

namespace grphx
{

namespace
{

constexpr float kCapsuleRadius = 0.35f;
constexpr float kCapsuleHalfHeight =
    0.55f;                                // cylinder part; total height = 2 * (0.55 + 0.35) = 1.8 m
constexpr float kTakeOffHalfLife = 0.08f; // seconds: switches into the jump,
constexpr float kLandHalfLife = 0.06f;    // out of it,
constexpr float kSlideHalfLife = 0.1f;    // into and out of a slide
constexpr float kAirDelay = 0.12f;        // seconds off the ground before the jump pose shows
constexpr float kTakeOffSpeed = 1.5f;     // metres per second up: a jump shows at once
constexpr float kEmoteHalfLife = 0.12f;   // seconds: how fast a switch into or out of an emote
                                          // settles (half of what is left, every this long)
constexpr float kFootProbe = 0.5f;        // metres above and below the capsule's ground probed
constexpr float kMaxFootOffset = 0.4f;    // the most a foot rises or the hips drop
constexpr float kMaxFootTilt = 0.5f;      // radians a planted foot tilts towards the ground
constexpr float kSecondarySettle = 1.5f;  // seconds a cut lets hair and garments settle
constexpr float kLockHeight = 0.14f;      // metres: an ankle lower than this may be planted
constexpr float kLockSpeed = 0.7f;        // metres per second: a planted ankle moves slower
constexpr float kMaxLockSlide = 0.22f;    // metres a lock may hold a foot from the animation's
constexpr float kLockInTime = 0.06f;      // seconds a lock takes to hold
constexpr float kLockOutTime = 0.15f;     // and to let go
constexpr size_t kGaitSamples = 120;      // phases measured per gait cycle
constexpr float kStanceHeight = 0.03f;    // metres above its lowest a planted foot gets, at least
constexpr float kStanceShare = 0.15f;     // or this share of how high it lifts
constexpr float kStillSpeed = 0.4f;     // metres per second in the world: a planted foot is slower
constexpr float kStillShare = 0.2f;     // or this share of the ground speed
constexpr size_t kStanceGap = 4;        // phases a stance may break for and still be one
constexpr int kStanceRounds = 4;        // of finding the stance and the ground speed together
constexpr float kMaxStride = 1.4f;      // the longest stride, against the fastest gait's
constexpr float kStrideShare = 0.6f;    // of a speed-up beyond the fastest gait: in the stride
constexpr float kLegSoftness = 0.05f;   // share of a leg's length its IK eases into (soft IK)
constexpr float kLegReach = 0.97f;      // share of a leg's length a warped stride may use
constexpr float kMaxStrideDrop = 0.12f; // metres the hips drop for a long stride
constexpr float kWallReach = 0.4f;      // beyond the capsule: how close a wall must be
constexpr float kWallSteepness = 0.35f; // a wall's normal may tilt up or down at most this much
constexpr float kWallLean = 0.35f;      // radians the model tilts away from a wall it runs along
constexpr float kWallSlideClearance = 0.15f; // the model's extra distance from a wall it slides
constexpr float kSurfStick = 3.0f;           // metres per second into a surfed face
constexpr float kSurfGrace = 0.05f;          // seconds a surf lasts without contact
constexpr float kSurfJumpPush = 2.5f;        // metres per second away from the face when jumping
constexpr float kSurfJumpCooldown = 0.15f;   // seconds before a face can be surfed again
                                             // down, so the jump pose's heels stay out of it
constexpr float kHangReach = 0.92f;          // share of its reach a character hangs below a ledge:
                                             // arms nearly straight, hands over the edge
constexpr float kLedgeProbe = 0.3f;          // how far beyond the capsule ledges are looked for
constexpr float kMinLedge = 0.35f;           // lower tops are steps, not ledges
constexpr float kStandRoom = 1.75f;          // headroom needed on top of a ledge to climb onto it
constexpr float kHandSpread = 0.22f;         // each hand's distance from the middle of the grip
constexpr float kGrabRising = 3.0f;          // rising faster than this, ledges are passed by
constexpr float kGripLead = 0.14f;  // how far ahead of its place the leading hand grips, shimmying
constexpr float kGripTrail = 0.04f; // and the trailing hand
constexpr float kGripSlack = 0.16f; // a hand this far from where it belongs moves there
constexpr float kGripMoveTime = 0.2f; // seconds to move a hand to its next grip
constexpr float kGripLift = 0.07f;    // a moving hand's highest point above the edge
constexpr float kHangSway = 0.1f;     // radians the body swings while one hand moves

// The character's left, hanging from a ledge.
glm::vec3 ledgeLeft(Ledge const &ledge)
{
    return glm::cross(glm::vec3(0.0f, 1.0f, 0.0f), -ledge.normal);
}

// Where the hands hold on, between them: just over the edge.
glm::vec3 gripCenter(Ledge const &ledge)
{
    return ledge.edge - ledge.normal * 0.05f + glm::vec3(0.0f, 0.03f, 0.0f);
}

float wrapAngle(float a)
{
    while (a > glm::pi<float>())
        a -= glm::two_pi<float>();
    while (a < -glm::pi<float>())
        a += glm::two_pi<float>();
    return a;
}

// How high a character's hands reach straight up, from its rest pose: shoulder height plus arm
// length. Zero without humanoid arm bones.
float overheadReach(SkinnedModel const &model)
{
    std::vector<glm::mat4> nodes;
    computeNodeTransforms(model, model.restPose, nodes);
    std::array<glm::vec3, 3> joints{};
    std::array<char const *, 3> const names{"leftUpperArm", "leftLowerArm", "leftHand"};
    for (size_t idx = 0; idx != names.size(); ++idx)
    {
        auto const found = model.humanBones.find(names[idx]);
        if (found == model.humanBones.end())
            return 0.0f;
        joints[idx] = glm::vec3(model.rootFix * nodes[static_cast<size_t>(found->second)][3]);
    }
    return joints[0].y + glm::length(joints[1] - joints[0]) + glm::length(joints[2] - joints[1]);
}

} // namespace

Player::Player(Physics &physics, SkinnedModel const &model, glm::vec3 spawnPosition) :
    d_physics(physics),
    d_model(model),
    d_motion(model)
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

    d_previousPosition = spawnPosition;
    d_idleClip = model.findClip("Idle");
    d_walkClip = model.findClip("Walking");
    d_jogClip = model.findClip("Jogging");
    d_runClip = model.findClip("Running");
    d_jumpClip = model.findClip("Jump");
    d_landClip = model.findClip("Landing");
    d_slideClip = model.findClip("Slide");
    measureReach();
    measureGaits();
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
    glm::vec3 const desired = wish * (input.sprint ? d_tuning.sprintSpeed : d_tuning.runSpeed);
    d_motionIntent = {desired.x, desired.z};
    d_faceCamera = faceCamera;
    if (glm::length(input.move) > 0.0f or input.jumpPressed or input.slide)
        d_emoting = false;

    d_previousPosition = position();
    d_ledgeCooldown = std::max(0.0f, d_ledgeCooldown - dt);
    d_redirect = std::max(0.0f, d_redirect - dt);
    if (updateLedge(input, wish, dt))
        return;
    d_character->UpdateGroundVelocity();
    JPH::Vec3 const current = d_character->GetLinearVelocity();
    JPH::Vec3 const groundVelocity = d_character->GetGroundVelocity();
    bool const onGround =
        d_character->GetGroundState() == JPH::CharacterVirtual::EGroundState::OnGround;
    bool const standing = onGround and current.GetY() - groundVelocity.GetY() < 0.1f;
    JPH::Vec3 const gravity = d_physics.system().GetGravity() * d_tuning.gravityScale;

    // Riding a ramp too steep to stand on: no walking, sliding or wall moves.
    glm::vec3 const groundNormal = toGlm(d_character->GetGroundNormal());
    // Jolt reports such a face as steep ground or, depending on the contact, as not supporting.
    // The contact can drop for a step at speed: a moment's grace keeps the ride smooth.
    JPH::CharacterVirtual::EGroundState const groundState = d_character->GetGroundState();
    bool const touching = (groundState == JPH::CharacterVirtual::EGroundState::OnSteepGround or
                           groundState == JPH::CharacterVirtual::EGroundState::NotSupported) and
        surfable(groundNormal);
    // Start only on a real ride: falling or moving into the face, or already moving along it,
    // and never while rising out of a jump. Brushing a steep face at low speed does nothing.
    d_surfCooldown = std::max(0.0f, d_surfCooldown - dt);
    glm::vec3 const velocityNow = toGlm(current);
    glm::vec3 const alongFace = velocityNow - groundNormal * glm::dot(velocityNow, groundNormal);
    bool const riding = current.GetY() <= 0.5f and
        (glm::dot(velocityNow, groundNormal) < -0.5f or glm::length(alongFace) > 2.0f);
    if (touching and (d_surfing or (d_surfCooldown == 0.0f and riding)))
    {
        d_surfNormal = groundNormal;
        d_surfGrace = kSurfGrace;
    }
    else
        d_surfGrace = std::max(0.0f, d_surfGrace - dt);
    d_surfing = d_surfGrace > 0.0f and (touching or not onGround);
    if (d_surfing)
    {
        glm::vec3 velocity = surfVelocity(velocityNow, wish, d_surfNormal, toGlm(gravity), dt);
        d_sliding = false;
        d_wallRunning = false;
        d_wallSliding = false;
        // The face is ground you can jump from: a buffered jump leaves it up and away, and the
        // grace must not pull the player straight back onto it.
        d_coyote = d_tuning.coyoteTime;
        d_airJumpsLeft = d_tuning.airJumps;
        d_jumpBuffered =
            input.jumpPressed ? d_tuning.jumpBuffer : std::max(0.0f, d_jumpBuffered - dt);
        if (d_jumpBuffered > 0.0f)
        {
            glm::vec3 const out = glm::normalize(glm::vec3(d_surfNormal.x, 0.0f, d_surfNormal.z));
            velocity = {
                velocity.x + out.x * kSurfJumpPush,
                d_tuning.jumpSpeed,
                velocity.z + out.z * kSurfJumpPush};
            d_jumpBuffered = 0.0f;
            d_coyote = 0.0f;
            d_surfing = false;
            d_surfGrace = 0.0f;
            d_surfCooldown = kSurfJumpCooldown;
            d_jumpRising = true;
            d_flightPhase = 0.08f;
            d_squashVelocity += 4.0f;
        }
        // Feet on the face, body leaning out over the drop, as on a wall run.
        glm::vec3 const away = glm::normalize(glm::vec3(d_surfNormal.x, 0.0f, d_surfNormal.z));
        d_lean = glm::mix(d_lean, away, smoothingFactor(8.0f, dt));
        d_wallClearance = glm::mix(d_wallClearance, glm::vec3(0.0f), smoothingFactor(12.0f, dt));
        d_character->SetLinearVelocity(toJolt(velocity));
        moveCharacter(dt);
        turn({velocity.x, 0.0f, velocity.z}, camForward, faceCamera, dt);
        updateSquash(false, current.GetY(), dt);
        return;
    }

    glm::vec3 horizontal(current.GetX(), 0.0f, current.GetZ());
    float const speed = glm::length(horizontal);

    // Start a slide when running fast enough; a fresh slide gets a small boost.
    d_slideCooldown = std::max(0.0f, d_slideCooldown - dt);
    if (not d_sliding and onGround and input.slide and speed >= d_tuning.slideMinSpeed)
    {
        d_sliding = true;
        if (d_slideCooldown == 0.0f)
        {
            horizontal += horizontal / speed * d_tuning.slideBoost;
            d_slideCooldown = 1.0f;
        }
    }
    if (d_sliding and (not input.slide or (onGround and speed < d_tuning.slideStopSpeed)))
        d_sliding = false;

    if (not onGround)
        horizontal = airVelocity(horizontal, desired, dt);
    else if (d_sliding)
    {
        // Gravity along the slope: downhill speeds the slide up, uphill slows it down.
        glm::vec3 const normal = toGlm(d_character->GetGroundNormal());
        glm::vec3 const g = toGlm(gravity);
        glm::vec3 const alongSlope = g - normal * glm::dot(g, normal);
        horizontal = slideVelocity(horizontal, wish, {alongSlope.x, 0.0f, alongSlope.z}, dt);
    }
    else
        horizontal = walkVelocity(horizontal, desired + glideVelocity(), dt);
    if (glm::length(horizontal) > d_tuning.maxSpeed)
        horizontal = glm::normalize(horizontal) * d_tuning.maxSpeed;

    // Vertical: stick to the ground, jump (keeping all horizontal speed), or keep falling.
    float vertical = standing ? 0.0f : current.GetY();
    updateWall(horizontal, vertical, wish, onGround, dt);
    glm::vec3 const velocity =
        jumpVelocity({horizontal.x, vertical, horizontal.z}, wish, desired, input, standing, dt);
    horizontal = {velocity.x, 0.0f, velocity.z};
    d_character->SetLinearVelocity(
        (standing ? groundVelocity : JPH::Vec3::sZero()) + toJolt(velocity));
    moveCharacter(dt);
    turn(horizontal, camForward, faceCamera, dt);
    updateSquash(onGround, current.GetY(), dt);
}

// Turns to face the movement direction (or the camera direction in first person).
void Player::turn(glm::vec3 horizontal, glm::vec3 camForward, bool faceCamera, float dt)
{
    float targetYaw = d_facingYaw;
    if (faceCamera)
        targetYaw = std::atan2(camForward.x, camForward.z);
    else if (d_wallSliding) // back to the wall, ready to kick off it
        targetYaw = std::atan2(d_wallNormal.x, d_wallNormal.z);
    else if (glm::length(horizontal) > 0.5f and not(d_emoting and d_emote.glides))
        targetYaw = std::atan2(horizontal.x, horizontal.z);
    d_facingYaw = wrapAngle(
        d_facingYaw + wrapAngle(targetYaw - d_facingYaw) * smoothingFactor(d_tuning.turnSpeed, dt));
}

bool Player::surfable(glm::vec3 normal) const
{
    float const steepness = glm::degrees(std::acos(std::clamp(normal.y, -1.0f, 1.0f)));
    return steepness >= d_tuning.surf.minSteepness and steepness <= d_tuning.surf.maxSteepness;
}

glm::vec3 Player::surfVelocity(
    glm::vec3 velocity, glm::vec3 wish, glm::vec3 normal, glm::vec3 gravity, float dt) const
{
    SurfControl const &surf = d_tuning.surf;
    velocity += gravity * surf.gravity * dt;
    // The input within the face: pushing into the ramp points up the face, against gravity.
    // Only its part across the motion counts, so holding forward neither helps nor hurts, and it
    // adds speed only up to holdSpeed along itself: turning, not pushing, keeps the speed (as air
    // strafing does in CS).
    glm::vec3 along = wish - normal * glm::dot(wish, normal);
    float const speed = glm::length(velocity);
    if (speed > 1.0f)
        along -= velocity / speed * glm::dot(along, velocity / speed);
    float const length = glm::length(along);
    if (length > 1e-3f)
    {
        glm::vec3 const direction = along / length;
        float const room =
            surf.holdSpeed * std::min(glm::length(wish), 1.0f) - glm::dot(velocity, direction);
        if (room > 0.0f)
            velocity += direction * std::min(room, surf.steer * dt);
    }
    float const into = glm::dot(velocity, normal);
    if (into < 0.0f) // the face carries the player: nothing goes into it, nothing is lost
        velocity -= normal * into;
    float const surfSpeed = glm::length(velocity);
    if (surfSpeed > d_tuning.maxSpeed)
        velocity *= d_tuning.maxSpeed / surfSpeed;
    // A little into the face, which stops it, so the contact holds from one step to the next.
    return velocity - normal * kSurfStick;
}

void Player::moveCharacter(float dt)
{
    JPH::CharacterVirtual::ExtendedUpdateSettings updateSettings;
    d_character->ExtendedUpdate(
        dt,
        d_physics.system().GetGravity() * d_tuning.gravityScale,
        updateSettings,
        d_physics.system().GetDefaultBroadPhaseLayerFilter(physics_layers::kMoving),
        d_physics.system().GetDefaultLayerFilter(physics_layers::kMoving),
        {},
        {},
        d_physics.tempAllocator());
}

bool Player::updateLedge(PlayerInput const &input, glm::vec3 wish, float dt)
{
    if (d_ledgeMove == LedgeMove::None and not grabLedge(wish))
        return false;
    faceWall(dt);
    glm::vec3 const up(0.0f, 1.0f, 0.0f);
    if (d_ledgeMove == LedgeMove::Climbing)
    {
        // Up first, then over the edge onto the top.
        d_climbTime = std::min(1.0f, d_climbTime + dt / d_climbDuration);
        float const rise = glm::smoothstep(0.0f, 0.6f, d_climbTime);
        float const over = glm::smoothstep(0.55f, 1.0f, d_climbTime);
        glm::vec3 const offset = d_climbTo - d_climbFrom;
        glm::vec3 const target =
            d_climbFrom + glm::vec3(offset.x * over, offset.y * rise, offset.z * over);
        d_character->SetLinearVelocity(toJolt((target - position()) / dt));
        d_character->SetPosition(JPH::RVec3(toJolt(target)));
        if (d_climbTime < 1.0f)
            return true;
        d_ledgeMove = LedgeMove::None;
        d_character->SetLinearVelocity(toJolt(-d_ledge.normal * d_climbExitSpeed));
        d_character->RefreshContacts(
            d_physics.system().GetDefaultBroadPhaseLayerFilter(physics_layers::kMoving),
            d_physics.system().GetDefaultLayerFilter(physics_layers::kMoving),
            {},
            {},
            d_physics.tempAllocator());
        return true;
    }

    // Hanging: drop, kick off the wall (jump while pulling away), climb up (jump), or shimmy.
    if (input.slide)
    {
        d_ledgeMove = LedgeMove::None;
        d_ledgeCooldown = 0.4f;
        d_character->SetLinearVelocity(JPH::Vec3::sZero());
        return false;
    }
    if (input.jumpPressed and glm::dot(wish, d_ledge.normal) > 0.5f)
    {
        d_ledgeMove = LedgeMove::None;
        d_ledgeCooldown = 0.3f;
        d_usedWall = d_ledge.normal;
        d_jumpRising = true;
        d_flightPhase = 0.08f;
        d_squashVelocity += 3.0f;
        d_character->SetLinearVelocity(
            toJolt(d_ledge.normal * d_tuning.wallJumpPush + up * d_tuning.wallJumpSpeed));
        moveCharacter(dt);
        return true;
    }
    if (input.jumpPressed)
    {
        startClimb(d_tuning.climbDuration, 0.0f);
        return true;
    }

    glm::vec3 const along = glm::cross(up, d_ledge.normal);
    float const side = glm::dot(wish, along);
    glm::vec3 const hang = d_ledge.edge + d_ledge.normal * (kCapsuleRadius + 0.05f);
    if (std::abs(side) > 0.3f)
    {
        // Only as far as the ledge goes: look for it a body's width ahead.
        // Faster while both hands hold on, slower while one moves: the body follows the hands.
        bool const holding = d_grips[0].step >= 1.0f and d_grips[1].step >= 1.0f;
        float const step = side * d_tuning.shimmySpeed * (holding ? 1.3f : 0.55f) * dt;
        glm::vec3 const reach = std::copysign(kCapsuleRadius, side) * along;
        glm::vec3 const ahead = hang - up * d_hangDepth + along * step + reach;
        std::optional<Ledge> const next = findLedge(ahead, -d_ledge.normal);
        if (next and glm::dot(next->normal, d_ledge.normal) > 0.8f)
        {
            d_ledge.edge = next->edge - reach;
            d_ledge.normal = next->normal;
        }
    }
    glm::vec3 const hold =
        d_ledge.edge + d_ledge.normal * (kCapsuleRadius + 0.05f) - up * d_hangDepth;
    glm::vec3 const target = glm::mix(position(), hold, smoothingFactor(18.0f, dt));
    d_character->SetLinearVelocity(toJolt((target - position()) / dt));
    d_character->SetPosition(JPH::RVec3(toJolt(target)));
    return true;
}

bool Player::grabLedge(glm::vec3 wish)
{
    // Only when moving towards it in the air, and not while still flying upwards past it.
    if (grounded() or d_ledgeCooldown > 0.0f or glm::length(wish) < 0.3f)
        return false;
    glm::vec3 const motion = velocity();
    if (motion.y > kGrabRising)
        return false;
    glm::vec3 const forward = glm::normalize(wish);
    std::optional<Ledge> const ledge = findLedge(position(), forward);
    if (not ledge or glm::dot(forward, -ledge->normal) < 0.5f)
        return false;

    d_ledge = *ledge;
    plantHands();
    d_wallRunning = false;
    d_wallSliding = false;
    d_sliding = false;
    d_jumpRising = false;
    d_emoting = false;
    d_lean = glm::vec3(0.0f);
    d_wallClearance = glm::vec3(0.0f);
    d_airJumpsLeft = d_tuning.airJumps;
    d_fallSpeed = 0.0f;
    if (ledge->height > d_tuning.mantleHeight)
    {
        d_ledgeMove = LedgeMove::Hanging;
        return true;
    }
    // Low enough to vault onto, keeping the speed towards it.
    float const speed = glm::dot(glm::vec3(motion.x, 0.0f, motion.z), -ledge->normal);
    startClimb(d_tuning.mantleDuration, std::clamp(speed, 2.0f, d_tuning.sprintSpeed));
    return true;
}

void Player::startClimb(float duration, float exitSpeed)
{
    d_ledgeMove = LedgeMove::Climbing;
    d_climbTime = 0.0f;
    d_climbDuration = std::max(duration, 0.05f);
    d_climbExitSpeed = exitSpeed;
    d_climbFrom = position();
    d_climbTo =
        d_ledge.edge - d_ledge.normal * (kCapsuleRadius + 0.1f) + glm::vec3(0.0f, 0.02f, 0.0f);
}

void Player::faceWall(float dt)
{
    float const target = std::atan2(-d_ledge.normal.x, -d_ledge.normal.z);
    d_facingYaw = wrapAngle(
        d_facingYaw + wrapAngle(target - d_facingYaw) * smoothingFactor(d_tuning.turnSpeed, dt));
}

std::optional<Ledge> Player::findLedge(glm::vec3 feet, glm::vec3 forward) const
{
    // Down onto the top, just beyond the capsule. A ray starting inside a block hits at once:
    // the wall goes higher than the hands reach.
    glm::vec3 const up(0.0f, 1.0f, 0.0f);
    glm::vec3 const probe = feet + forward * (kCapsuleRadius + kLedgeProbe);
    glm::vec3 const above = probe + up * (d_tuning.hangReach + 0.1f);
    std::optional<RayHit> const top = d_physics.raycastStatic(above, probe + up * kMinLedge);
    if (not top or top->normal.y < 0.7f or top->point.y > above.y - 0.01f)
        return std::nullopt;
    float const height = top->point.y - feet.y;
    if (height > d_tuning.hangReach)
        return std::nullopt;

    // The wall's face just below the top gives the edge and the way the wall faces.
    glm::vec3 const level = feet + up * (height - 0.1f);
    std::optional<RayHit> const wall =
        d_physics.raycastStatic(level, level + forward * (kCapsuleRadius + kLedgeProbe + 0.1f));
    if (not wall or std::abs(wall->normal.y) > kWallSteepness)
        return std::nullopt;
    glm::vec3 const normal = glm::normalize(glm::vec3(wall->normal.x, 0.0f, wall->normal.z));
    glm::vec3 const edge(wall->point.x, top->point.y, wall->point.z);

    // Room to stand on top.
    glm::vec3 const stand = edge - normal * (kCapsuleRadius + 0.1f) + up * 0.05f;
    if (d_physics.raycastStatic(stand, stand + up * kStandRoom))
        return std::nullopt;
    return Ledge{edge, normal, height};
}

glm::vec3 Player::jumpVelocity(
    glm::vec3 velocity,
    glm::vec3 wish,
    glm::vec3 desired,
    PlayerInput const &input,
    bool standing,
    float dt)
{
    // Forgiving timing: a jump still works just after running off a ledge (coyote time) and
    // when pressed just before landing (buffer).
    if (standing)
    {
        d_coyote = d_tuning.coyoteTime;
        d_airJumpsLeft = d_tuning.airJumps;
    }
    else
        d_coyote = std::max(0.0f, d_coyote - dt);
    d_jumpBuffered = input.jumpPressed ? d_tuning.jumpBuffer : std::max(0.0f, d_jumpBuffered - dt);

    glm::vec3 horizontal(velocity.x, 0.0f, velocity.z);
    float const speed = glm::length(horizontal);
    if (d_jumpBuffered > 0.0f and d_coyote > 0.0f)
    {
        // Jump: all horizontal speed carries over; out of a slide it gets a little extra.
        if (d_sliding and speed > 0.1f)
            horizontal += horizontal / speed * d_tuning.slideJumpBoost;
        velocity = {horizontal.x, d_tuning.jumpSpeed, horizontal.z};
        d_coyote = 0.0f;
        d_jumpBuffered = 0.0f;
        d_flightPhase = 0.08f;
        d_jumpRising = true;
        d_sliding = false;
        d_squashVelocity += 4.0f; // stretch on take-off
    }
    else if (d_jumpBuffered > 0.0f and d_wallGrace > 0.0f and not standing)
    {
        // Wall jump: off the wall and up, keeping the speed along it. Not off the same wall
        // twice in a row, but back and forth between two walls as often as you like.
        glm::vec3 const along = horizontal - d_wallNormal * glm::dot(horizontal, d_wallNormal);
        horizontal = along + d_wallNormal * d_tuning.wallJumpPush;
        velocity = {horizontal.x, d_tuning.wallJumpSpeed, horizontal.z};
        d_usedWall = d_wallNormal;
        d_wallGrace = 0.0f;
        d_redirect = d_tuning.air.redirectTime;
        d_wallRunning = false;
        d_jumpBuffered = 0.0f;
        d_flightPhase = 0.08f;
        d_jumpRising = true;
        d_squashVelocity += 3.0f;
    }
    else if (input.jumpPressed and not standing and d_airJumpsLeft > 0)
    {
        // Double jump: a fresh kick upwards and an instant turn towards the input, at full speed.
        if (glm::length(wish) > 0.1f)
            horizontal = glm::normalize(wish) * std::max(speed, glm::length(desired));
        velocity = {horizontal.x, d_tuning.doubleJumpSpeed, horizontal.z};
        --d_airJumpsLeft;
        d_redirect = d_tuning.air.redirectTime;
        d_jumpBuffered = 0.0f;
        d_flightPhase = 0.08f;
        d_jumpRising = true;
        d_squashVelocity += 3.0f;
    }

    // Variable height: letting go while rising cuts the jump short.
    if (d_jumpRising and (not input.jumpHeld or velocity.y <= 0.0f))
    {
        if (velocity.y > 0.0f)
            velocity.y *= d_tuning.jumpCut;
        d_jumpRising = false;
    }

    // Quick up, a short hang at the top of a held jump, then a faster fall.
    float gravityScale = d_tuning.gravityScale;
    if (d_wallRunning)
        gravityScale *= d_tuning.wallRunGravity;
    else if (velocity.y < 0.0f and not standing)
        gravityScale *= d_tuning.fallGravity;
    else if (d_jumpRising and velocity.y < 2.0f)
        gravityScale *= d_tuning.apexGravity;
    velocity.y += d_physics.system().GetGravity().GetY() * gravityScale * dt;
    if (d_wallSliding)
        velocity.y = std::max(velocity.y, -d_tuning.wallSlideSpeed);
    return velocity;
}

void Player::updateWall(
    glm::vec3 &horizontal, float &vertical, glm::vec3 wish, bool onGround, float dt)
{
    glm::vec3 const leanTarget = d_wallRunning ? d_wallNormal : glm::vec3(0.0f);
    d_lean = glm::mix(d_lean, leanTarget, smoothingFactor(8.0f, dt));
    glm::vec3 const clearTarget =
        d_wallSliding ? d_wallNormal * kWallSlideClearance : glm::vec3(0.0f);
    d_wallClearance = glm::mix(d_wallClearance, clearTarget, smoothingFactor(12.0f, dt));
    if (onGround)
    {
        d_wallRunning = false;
        d_wallSliding = false;
        d_wallGrace = 0.0f;
        d_usedWall = glm::vec3(0.0f);
        return;
    }

    // Touching a wall makes a wall jump possible and gives the double jump back; a wall already
    // used only does so again after landing.
    std::optional<glm::vec3> const wall = findWall(horizontal, wish);
    bool const fresh = wall and glm::dot(*wall, d_usedWall) < 0.9f;
    if (wall and (fresh or d_wallRunning))
    {
        d_wallNormal = *wall;
        d_wallGrace = d_tuning.wallJumpGrace;
        d_airJumpsLeft = d_tuning.airJumps;
    }
    else
        d_wallGrace = std::max(0.0f, d_wallGrace - dt);

    glm::vec3 const normal = wall ? *wall : d_wallNormal;
    glm::vec3 const along = horizontal - normal * glm::dot(horizontal, normal);
    float const alongSpeed = glm::length(along);
    if (d_wallRunning)
    {
        // Ends when the wall does, when time runs out, when too slow, or when steering away.
        d_wallRunTime += dt;
        if (not wall or d_wallRunTime > d_tuning.wallRunDuration or
            alongSpeed < 0.6f * d_tuning.wallRunMinSpeed or glm::dot(wish, normal) > 0.5f)
            d_wallRunning = false;
    }
    else if (
        fresh and alongSpeed >= d_tuning.wallRunMinSpeed and
        glm::dot(wish, along / alongSpeed) > 0.3f and
        heightAboveGround() >= d_tuning.wallRunMinHeight)
    {
        // Moving fast along a wall in the air, holding forward: run on it.
        d_wallRunning = true;
        d_wallRunTime = 0.0f;
        d_usedWall = normal;
        vertical = d_tuning.wallRunLift; // caught by the wall, whether rising or falling
        d_jumpRising = false;
    }

    if (d_wallRunning)
    {
        // Along the wall at undiminished speed, held lightly against it.
        horizontal = along / alongSpeed * glm::length(horizontal) - normal * 1.5f;
        vertical = std::max(vertical, -d_tuning.wallSlideSpeed);
    }
    // Falling while pressing into a wall: slide down it slowly.
    d_wallSliding =
        not d_wallRunning and wall and vertical < 0.0f and glm::dot(wish, -*wall) > 0.3f;
}

std::optional<glm::vec3> Player::findWall(glm::vec3 horizontal, glm::vec3 wish) const
{
    // Rays from chest height: towards the wall being run along, to both sides of the motion,
    // ahead, and where the input points.
    std::array<glm::vec3, 5> directions{};
    size_t count = 0;
    if (d_wallRunning)
        directions[count++] = -d_wallNormal;
    float const speed = glm::length(horizontal);
    if (speed > 0.5f)
    {
        glm::vec3 const forward = horizontal / speed;
        glm::vec3 const side = glm::cross(forward, glm::vec3(0.0f, 1.0f, 0.0f));
        directions[count++] = side;
        directions[count++] = -side;
        directions[count++] = forward;
    }
    if (glm::length(wish) > 0.1f)
        directions[count++] = glm::normalize(wish);

    glm::vec3 const chest = position() + glm::vec3(0.0f, kCapsuleHalfHeight + kCapsuleRadius, 0.0f);
    for (size_t idx = 0; idx != count; ++idx)
    {
        std::optional<RayHit> const hit =
            d_physics.raycastStatic(chest, chest + directions[idx] * (kCapsuleRadius + kWallReach));
        if (not hit or std::abs(hit->normal.y) > kWallSteepness)
            continue;
        return glm::normalize(glm::vec3(hit->normal.x, 0.0f, hit->normal.z));
    }
    return std::nullopt;
}

float Player::heightAboveGround() const
{
    glm::vec3 const feet = position() + glm::vec3(0.0f, 0.05f, 0.0f);
    std::optional<RayHit> const hit =
        d_physics.raycastStatic(feet, feet - glm::vec3(0.0f, 50.0f, 0.0f));
    return hit ? feet.y - hit->point.y : 50.0f;
}

void Player::updateSquash(bool onGround, float verticalSpeed, float dt)
{
    // Landing squashes the model, harder after a longer fall.
    if (onGround and not d_wasGrounded)
    {
        d_squashVelocity -= std::min(d_fallSpeed, 20.0f) * 0.3f;
        d_landTime = 0.0f;
        d_landWeight = glm::smoothstep(1.0f, 9.0f, d_fallSpeed);
    }
    d_fallSpeed = onGround ? 0.0f : std::max(0.0f, -verticalSpeed);
    d_wasGrounded = onGround;

    // A damped spring back to the normal shape.
    float const step = std::min(dt, 1.0f / 30.0f);
    d_squashVelocity += (-260.0f * d_squash - 16.0f * d_squashVelocity) * step;
    d_squash = std::clamp(d_squash + d_squashVelocity * step, -0.3f, 0.3f);
}

glm::vec3 Player::walkVelocity(glm::vec3 horizontal, glm::vec3 desired, float dt) const
{
    float const speed = glm::length(horizontal);
    float const desiredSpeed = glm::length(desired);
    if (desiredSpeed < 0.1f)
        return glm::mix(horizontal, glm::vec3(0.0f), smoothingFactor(d_tuning.groundBraking, dt));
    glm::vec3 const direction = desired / desiredSpeed;
    // From standing, or reversing hard: a quick skid into the new direction.
    if (speed < 0.5f or glm::dot(horizontal / speed, direction) < -0.3f)
        return glm::mix(
            horizontal, desired, smoothingFactor(d_tuning.groundAcceleration * 1.5f, dt));

    // Turning keeps the speed: the direction swings round, the speed changes separately.
    // Faster than the target (after a slide or a landing): bleed the extra off slowly so the
    // momentum carries over.
    glm::vec3 const turned = glm::normalize(
        glm::mix(horizontal / speed, direction, smoothingFactor(d_tuning.turnGrip, dt)));
    float const rate =
        speed > desiredSpeed ? d_tuning.groundDeceleration : d_tuning.groundAcceleration;
    return turned * glm::mix(speed, desiredSpeed, smoothingFactor(rate, dt));
}

glm::vec3 Player::slideVelocity(
    glm::vec3 horizontal, glm::vec3 wish, glm::vec3 slopeAcceleration, float dt) const
{
    horizontal += slopeAcceleration * d_tuning.slideGravity * dt;
    horizontal *= 1.0f - smoothingFactor(d_tuning.slideFriction, dt);

    // Steering turns the slide without adding speed.
    float const speed = glm::length(horizontal);
    if (glm::length(wish) < 0.1f or speed < 0.1f)
        return horizontal;
    glm::vec3 const turned = glm::mix(
        horizontal, glm::normalize(wish) * speed, smoothingFactor(d_tuning.slideSteering, dt));
    return glm::length(turned) > 1e-3f ? glm::normalize(turned) * speed : horizontal;
}

glm::vec3 Player::airVelocity(glm::vec3 horizontal, glm::vec3 desired, float dt) const
{
    // Momentum first: turning keeps the speed, pushing forwards only speeds up to the running
    // speed, and only a deliberate pull backwards brakes.
    AirControl const &air = d_tuning.air;
    float const desiredSpeed = glm::length(desired);
    if (desiredSpeed < 0.1f)
        return horizontal;
    glm::vec3 const direction = desired / desiredSpeed;
    float const speed = glm::length(horizontal);
    if (speed < 0.5f) // nearly still: no direction to turn, push towards the input
    {
        glm::vec3 const pushed = horizontal + direction * air.acceleration * dt;
        float const limit = std::max(speed, desiredSpeed);
        return glm::length(pushed) > limit ? glm::normalize(pushed) * limit : pushed;
    }
    glm::vec3 const heading = horizontal / speed;
    float const alignment = glm::dot(heading, direction);
    if (alignment < std::cos(glm::radians(air.brakeAngle)))
        return heading * std::max(0.0f, speed - air.brake * dt);

    // Turn at an angular rate, at least as quickly as a sideways push of `acceleration` would.
    float const sprint = d_tuning.sprintSpeed;
    float const falloff = std::pow(sprint / std::max(speed, sprint), air.turnFalloff);
    float const boost = d_redirect > 0.0f ? air.redirectTurn : 1.0f;
    float const rate =
        std::max(glm::radians(air.turnRate) * falloff * boost, air.acceleration / speed);
    float const step = std::min(std::acos(std::clamp(alignment, -1.0f, 1.0f)), rate * dt);
    glm::vec3 const side = direction - heading * alignment;
    float const sideLength = glm::length(side);
    glm::vec3 const turned = sideLength > 1e-5f
        ? heading * std::cos(step) + side / sideLength * std::sin(step)
        : heading;

    float const gain = air.acceleration * dt * std::max(0.0f, glm::dot(turned, direction));
    return turned * (speed < desiredSpeed ? std::min(desiredSpeed, speed + gain) : speed);
}

void Player::animate(float dt)
{
    float const speed = horizontalSpeed();

    // Running along a wall plays the run cycle, like running on the ground; surfing slides.
    bool const footing = grounded() or d_wallRunning or d_surfing;
    d_offGround = footing ? 0.0f : d_offGround + dt;
    bool const inertialized = d_tuning.methods.inertialization;
    if (inertialized)
    {
        // Switch at once and let the inertializer smooth it; a moment off the ground running
        // down a slope is no jump.
        bool const airborne =
            not footing and (d_offGround >= kAirDelay or velocity().y > kTakeOffSpeed);
        float const air = airborne ? 1.0f : 0.0f;
        if (air != d_air)
            switchMotion(airborne ? kTakeOffHalfLife : kLandHalfLife);
        d_air = air;
    }
    else
        d_air = glm::mix(d_air, footing ? 0.0f : 1.0f, smoothingFactor(footing ? 14.0f : 8.0f, dt));
    d_idleTime += dt;
    auto const clipDuration = [&](int clip)
    {
        return clip < 0 ? 1.0f
                        : std::max(d_model.clips[static_cast<size_t>(clip)].duration, 0.001f);
    };
    auto sample = [&](int clip, float time, Pose &pose)
    {
        pose = d_model.restPose;
        if (clip < 0)
            return;
        AnimationClip const &c = d_model.clips[static_cast<size_t>(clip)];
        sampleClip(c, c.duration > 0.0f ? std::fmod(time, c.duration) : 0.0f, pose);
    };

    d_poseD = d_blended; // last frame's pose: motion matching continues from its feet
    blendGaits(speed, dt);

    // Sideways and backwards (when facing the camera) come from motion matching.
    glm::vec2 const forward(std::sin(d_facingYaw), std::cos(d_facingYaw));
    glm::vec2 const left(forward.y, -forward.x);
    auto local = [&](glm::vec2 world)
    { return glm::vec2(glm::dot(left, world), glm::dot(forward, world)); };
    glm::vec3 const motion = velocity();
    glm::vec2 const travel = local({motion.x, motion.z});
    float const travelSpeed = glm::length(travel);
    float const sideways = d_faceCamera and travelSpeed > 0.3f
        ? 1.0f - glm::smoothstep(0.55f, 0.85f, travel.y / travelSpeed)
        : 0.0f;
    float const matched = sideways * glm::smoothstep(0.3f, 1.2f, travelSpeed);
    d_matched = matched;
    d_motion.update(
        d_poseB,
        d_model,
        d_poseD,
        travel,
        local(d_motionIntent),
        dt,
        footing and not d_sliding and not d_surfing and matched > 0.0f,
        inertialized);
    if (matched > 0.0f)
    {
        d_poseC = d_blended;
        blendPoses(d_poseC, d_poseB, matched, d_blended);
    }

    blendEmote(dt);

    if (d_air > 0.01f and d_jumpClip >= 0)
    {
        float const duration = d_model.clips[static_cast<size_t>(d_jumpClip)].duration;
        float const vertical = velocity().y;
        float const rise = std::max(1.0f, d_tuning.jumpSpeed);
        float const phase = 0.08f + 0.80f * glm::smoothstep(-rise, rise, -vertical);
        float const targetPhase = footing ? 0.88f : phase;
        d_flightPhase = glm::mix(d_flightPhase, targetPhase, smoothingFactor(18.0f, dt));
        sample(d_jumpClip, d_flightPhase * duration, d_poseD);
        d_poseA = d_blended;
        blendPoses(d_poseA, d_poseD, d_air, d_blended);
    }
    animateLedge(dt);

    if (d_landWeight > 0.0f and d_landClip >= 0)
    {
        float const phase = d_landTime / clipDuration(d_landClip);
        float const enter = inertialized ? 1.0f : glm::smoothstep(0.0f, 0.14f, phase);
        float const weight = d_landWeight * enter * (1.0f - glm::smoothstep(0.28f, 1.0f, phase));
        if (phase >= 1.0f or not footing)
            d_landWeight = 0.0f;
        else
        {
            sample(d_landClip, d_landTime, d_poseD);
            d_poseA = d_blended;
            blendPoses(d_poseA, d_poseD, weight, d_blended);
            d_landTime += dt;
        }
    }

    float const slide = (d_sliding and grounded()) or d_surfing ? 1.0f : 0.0f;
    if (inertialized and slide != d_slide)
        switchMotion(kSlideHalfLife);
    d_slide = inertialized
        ? slide
        : glm::mix(d_slide, slide, smoothingFactor(slide > 0.0f ? 14.0f : 8.0f, dt));
    if (d_slide > 0.01f and d_slideClip >= 0)
    {
        float const brace = glm::smoothstep(2.0f, 13.0f, speed);
        sample(d_slideClip, 0.5f * clipDuration(d_slideClip) * brace, d_poseD);
        d_poseA = d_blended;
        blendPoses(d_poseA, d_poseD, d_slide, d_blended);
    }

    float const turn = dt > 1e-5f ? wrapAngle(d_facingYaw - d_animationYaw) / dt : 0.0f;
    d_animationYaw = d_facingYaw;
    // Hold each visual fixation between quick glances. Turns draw attention back to the path.
    if (d_idleTime >= d_nextGlance)
    {
        d_glance = 0.12f * std::sin(2.39f * d_idleTime + 0.7f);
        d_nextGlance = d_idleTime + 2.2f + 0.7f * std::cos(1.37f * d_idleTime);
    }
    float const attention = 1.0f - glm::smoothstep(0.2f, 3.0f, speed);
    float const bank = std::clamp(turn * speed * 0.026f, -0.22f, 0.22f);
    d_turnLean = glm::mix(
        d_turnLean, bank * (1.0f - d_air) * (1.0f - 0.45f * d_slide), smoothingFactor(7.0f, dt));
    auto const spine = d_model.humanBones.find("spine");
    if (spine != d_model.humanBones.end())
    {
        NodePose &chest = d_blended[static_cast<size_t>(spine->second)];
        chest.rotation = glm::angleAxis(-d_turnLean, glm::vec3(0, 0, 1)) * chest.rotation;
    }
    d_gazeYaw = glm::mix(
        d_gazeYaw,
        std::clamp(d_glance * attention + turn * 0.055f, -0.16f, 0.16f),
        smoothingFactor(14.0f, dt));
    d_relaxed =
        (0.08f + attention * (0.12f + 0.025f * std::sin(d_idleTime * 0.81f))) * (1.0f - d_air);
    float const blinkTime = d_idleTime - d_nextBlink;
    d_blink = glm::smoothstep(0.0f, 0.055f, blinkTime) *
        (1.0f - glm::smoothstep(0.055f, 0.18f, blinkTime));
    if (blinkTime >= 0.18f)
        d_nextBlink = d_idleTime + 3.2f + 1.3f * std::sin(d_idleTime * 2.18f);
    if (d_emote.talks) // a friendlier face while talking
        d_relaxed = glm::mix(d_relaxed, 0.45f, d_emoteWeight);

    if (d_tuning.methods != d_methodsShown) // another method takes over: a cut
    {
        d_methodsShown = d_tuning.methods;
        d_inertializer.reset();
    }
    if (not d_shown or not d_retarget)
    {
        inertialize(d_blended, dt);
        warpStride(d_blended, d_model);
        plantFeet(d_blended, d_model, dt);
        reachForLedge(d_blended, d_model);
        computePalette(d_model, d_blended, d_palette);
        return;
    }
    // Locomotion uses outfit clearance. Jump and slide keep their authored arm gestures.
    float const clearance = (1.0f - d_air) * (1.0f - d_slide) * (1.0f - d_reach);
    EmotePlay play;
    if (float const length = emoteDuration(); d_emoteWeight > 0.0f and length > 0.0f)
    {
        float const time = d_emote.loop ? std::fmod(d_emoteTime, length) : d_emoteTime;
        play = {
            .emote = &d_emote,
            .fraction = std::min(time / length, 1.0f),
            .weight = d_emoteWeight,
            .bodyReach = d_tuning.methods.bodyReach};
    }
    Pose pose = poseCharacter(
        d_model, *d_shown, *d_retarget, d_emoteFit, d_blended, play, d_gazeYaw, clearance);
    inertialize(pose, dt);
    warpStride(pose, *d_shown);
    plantFeet(pose, *d_shown, dt);
    reachForLedge(pose, *d_shown);
    updateLegTissue(pose, dt);
    glm::mat4 const toWorld = modelMatrix();
    // A contact sheet freezes time while the crossfade finishes. Settle the garment from
    // the finished pose so the first tile gets the same treatment as the following tiles.
    bool const settle = d_settleSecondary and emoteSettled();
    if (settle)
        d_settleSecondary = false;
    float const settleSeconds = settle ? kSecondarySettle : 0.0f;
    d_secondary.advance(pose, *d_shown, toWorld, dt, d_tuning.secondaryMotion, settleSeconds);

    d_secondary.skin(d_palette, *d_shown, pose);
}

void Player::animateLedge(float dt)
{
    float target = 0.0f;
    if (d_ledgeMove == LedgeMove::Hanging)
        target = 1.0f;
    else if (d_ledgeMove == LedgeMove::Climbing) // hands push down, then let go at the top
        target = 1.0f - glm::smoothstep(0.6f, 0.95f, d_climbTime);
    if (d_ledgeMove != LedgeMove::None)
        moveHands(dt);
    d_reach = glm::mix(d_reach, target, smoothingFactor(14.0f, dt));
    if (d_reach < 0.01f)
        return;

    if (d_ledgeMove == LedgeMove::Climbing)
    {
        // Bring the shoulders over the top as the arms change from pulling to pressing.
        float const lean = glm::smoothstep(0.18f, 0.62f, d_climbTime) *
            (1.0f - glm::smoothstep(0.72f, 1.0f, d_climbTime));
        if (auto const spine = d_model.humanBones.find("spine"); spine != d_model.humanBones.end())
        {
            NodePose &chest = d_blended[static_cast<size_t>(spine->second)];
            chest.rotation = glm::angleAxis(0.28f * lean, glm::vec3(1, 0, 0)) * chest.rotation;
        }
    }

    computeNodeTransforms(d_model, d_blended, d_nodes);
    glm::vec3 const up(0.0f, 1.0f, 0.0f);
    glm::vec3 const forward = glm::angleAxis(-d_facingYaw, up) * -d_ledge.normal;
    swayFromHands(forward);
}

void Player::reachForLedge(Pose &pose, SkinnedModel const &model)
{
    if (d_reach < 0.01f)
        return;
    glm::mat4 const toSkeleton = glm::inverse(modelMatrix());
    auto const point = [&](glm::vec3 world) { return glm::vec3(toSkeleton * glm::vec4(world, 1)); };
    auto const direction = [&](glm::vec3 world)
    { return glm::normalize(glm::vec3(toSkeleton * glm::vec4(world, 0))); };

    // The elbows hang down and a little out, close to the body. As the shoulders come over the
    // hands to press, they tuck in further.
    glm::vec3 const up(0.0f, 1.0f, 0.0f);
    float const press =
        d_ledgeMove == LedgeMove::Climbing ? glm::smoothstep(0.30f, 0.68f, d_climbTime) : 0.0f;
    float const spread = glm::mix(0.35f, 0.2f, press);
    glm::vec3 const elbow = -up + d_ledge.normal * 0.15f;
    glm::vec3 const left = ledgeLeft(d_ledge);
    reachLimb(
        pose,
        model,
        limbChain(model, "leftHand"),
        point(handPosition(0)),
        direction(elbow + left * spread),
        d_reach);
    reachLimb(
        pose,
        model,
        limbChain(model, "rightHand"),
        point(handPosition(1)),
        direction(elbow - left * spread),
        d_reach);
}

void Player::plantHands()
{
    glm::vec3 const left = ledgeLeft(d_ledge);
    glm::vec3 const center = gripCenter(d_ledge);
    d_grips[0] = {.at = center + left * kHandSpread};
    d_grips[1] = {.at = center - left * kHandSpread};
}

void Player::moveHands(float dt)
{
    for (Grip &grip : d_grips)
        if (grip.step < 1.0f)
        {
            grip.step = std::min(grip.step + dt / kGripMoveTime, 1.0f);
            grip.at = glm::mix(grip.from, grip.to, glm::smoothstep(0.0f, 1.0f, grip.step));
            return;
        }

    // A pull-up starts from the grips already on the ledge.
    if (d_ledgeMove != LedgeMove::Hanging)
        return;

    glm::vec3 const left = ledgeLeft(d_ledge);
    glm::vec3 const center = gripCenter(d_ledge);
    float const sideways = glm::dot(velocity(), left);
    float const heading = std::abs(sideways) > 0.2f ? std::copysign(1.0f, sideways) : 0.0f;
    // The leading hand goes first when both could.
    size_t const first = heading < 0.0f ? 1 : 0;
    for (size_t const hand : {first, 1 - first})
    {
        float const side = hand == 0 ? 1.0f : -1.0f;
        float const ahead = side == heading ? kGripLead : kGripTrail;
        glm::vec3 const place = center + left * (side * kHandSpread + heading * ahead);
        Grip &grip = d_grips[hand];
        if (glm::length(place - grip.at) > kGripSlack)
        {
            grip.from = grip.at;
            grip.to = place;
            grip.step = 0.0f;
            return;
        }
    }
}

void Player::swayFromHands(glm::vec3 forward)
{
    // Rolls towards the holding hand: a moving left hand swings the legs to the right.
    float roll = 0.0f;
    for (size_t hand = 0; hand < d_grips.size(); ++hand)
    {
        float const side = hand == 0 ? 1.0f : -1.0f;
        roll -= side * std::sin(glm::pi<float>() * d_grips[hand].step);
    }
    auto const hips = d_model.humanBones.find("hips");
    if (hips == d_model.humanBones.end() or std::abs(roll) < 1e-4f)
        return;
    auto const node = static_cast<size_t>(hips->second);
    glm::quat const world = rotationOf(d_nodes[node]);
    glm::quat const swing = glm::angleAxis(roll * kHangSway * d_reach, forward);
    NodePose &pose = d_blended[node];
    pose.rotation = pose.rotation * glm::inverse(world) * swing * world;
}

glm::vec3 Player::handPosition(size_t hand) const
{
    float const lift = std::sin(glm::pi<float>() * d_grips[hand].step); // 0 when planted
    return d_grips[hand].at + glm::vec3(0.0f, kGripLift * lift, 0.0f) +
        d_ledge.normal * (0.05f * lift);
}

void Player::playEmote(Emote const &emote)
{
    int const clip = d_model.findClip(emote.name);
    if (clip < 0 or not grounded())
        return;
    bool const finished = not d_emote.loop and d_emoteTime >= emoteDuration();
    if (clip != d_emoteClip or d_emoteWeight < 0.01f or finished)
        d_emoteTime = 0.0f;
    d_emoteClip = clip;
    d_emoting = true;
    d_emote = emote;
}

std::optional<std::string> Player::emoteFollowUp() const
{
    if (not d_emoting or d_emote.loop or d_emote.then.empty() or d_emoteFrozen)
        return std::nullopt;
    if (d_emoteTime < emoteDuration())
        return std::nullopt;
    return d_emote.then;
}

float Player::emoteDuration() const
{
    if (d_emoteClip < 0)
        return 0.0f;
    return d_model.clips[static_cast<size_t>(d_emoteClip)].duration;
}

glm::vec3 Player::glideVelocity() const
{
    if (not d_emoting or not d_emote.glides or d_emoteClip < 0 or d_emoteFrozen)
        return glm::vec3(0.0f);
    float const speed = d_model.clips[static_cast<size_t>(d_emoteClip)].speed *
        maxScale(d_model.rootFix) * d_emoteWeight;
    return -speed * glm::vec3(std::sin(d_facingYaw), 0.0f, std::cos(d_facingYaw));
}

void Player::blendEmote(float dt)
{
    if (not grounded())
        d_emoting = false;
    float const target = d_emoting ? 1.0f : 0.0f;
    // Full weight at once: the inertializer smooths the switch (see inertialize). Without it,
    // a crossfade.
    d_emoteWeight = d_tuning.methods.inertialization
        ? target
        : glm::mix(d_emoteWeight, target, smoothingFactor(d_emoting ? 6.0f : 10.0f, dt));
    d_mouth = 0.0f;
    if (not d_emoting and d_emoteWeight < 0.005f) // stopped, or faded out
    {
        d_emoteClip = -1;
        d_emote = {};
        d_emoteWeight = 0.0f;
    }
    if (d_emoteClip < 0)
        return;
    AnimationClip const &clip = d_model.clips[static_cast<size_t>(d_emoteClip)];
    float const length = std::max(clip.duration, 0.001f);
    if (d_emoteFrozen)
        d_emoteTime = *d_emoteFrozen;
    // A one-shot emote ends after one play, unless it holds its last pose or continues with
    // another emote (which the caller starts; see emoteFollowUp).
    bool const finished = not d_emote.loop and d_emoteTime >= length;
    if (finished and d_emoting and not d_emote.hold and d_emote.then.empty() and not d_emoteFrozen)
        d_emoting = false;
    d_poseD = d_model.restPose;
    sampleClip(clip, d_emote.loop ? std::fmod(d_emoteTime, length) : d_emoteTime, d_poseD);
    d_poseA = d_blended;
    blendPoses(d_poseA, d_poseD, d_emoteWeight, d_blended);
    if (not d_emoteFrozen)
        d_emoteTime += dt;
    if (not d_emote.talks)
        return;
    // Speech: syllables about five times a second, in phrases with pauses between them.
    float const turn = glm::two_pi<float>() * d_emoteTime;
    float const syllable = 0.5f - 0.5f * std::cos(4.7f * turn + 1.3f * std::sin(0.9f * turn));
    float const phrase =
        glm::smoothstep(-0.2f, 0.4f, std::sin(0.37f * turn) + 0.5f * std::sin(0.83f * turn + 1.0f));
    d_mouth = 0.8f * syllable * phrase * d_emoteWeight;
}

void Player::switchMotion(float halfLife)
{
    // Two switches in one frame: the quicker settles both.
    d_switch = d_switch > 0.0f ? std::min(d_switch, halfLife) : halfLife;
}

void Player::inertialize(Pose &pose, float dt)
{
    int const posed = d_emoteWeight > 0.0f ? d_emoteClip : -1;
    if (not d_tuning.methods.inertialization)
    {
        d_inertializer.reset();
        d_posedEmote = posed;
        d_switch = 0.0f;
        return;
    }
    if (posed != d_posedEmote)
        d_switch = d_switch > 0.0f ? std::min(d_switch, kEmoteHalfLife) : kEmoteHalfLife;
    d_posedEmote = posed;
    if (d_switch > 0.0f)
        d_inertializer.transition(d_switch);
    d_switch = 0.0f;
    d_inertializer.apply(pose, dt);
}

// Foot locking: while the animation holds a foot on the ground (low and nearly still in the
// world), it stays where it landed, so a gait that doesn't quite match the ground speed, a turn
// or a stop doesn't slide it. Returns how far to move the animated ankle (`ankle`, in the world)
// sideways to its lock; the lock lets go when the foot lifts or the leg would stretch too far,
// and fades out instead of snapping back.
std::optional<bool> Player::gaitPlanted(size_t side) const
{
    bool const gaits = d_gaitPair[0] >= 0 and d_emoteWeight <= 0.0f and d_air < 0.5f and
        d_slide < 0.5f and d_matched < 0.5f and not d_wallRunning and
        d_ledgeMove == LedgeMove::None;
    if (not gaits)
        return std::nullopt;
    if (d_gaitShare < 0.5f) // standing
        return true;
    std::vector<bool> const &contact =
        d_gaitContact[static_cast<size_t>(d_gaitPair[d_gaitBetween < 0.5f ? 0 : 1])][side];
    if (contact.empty())
        return std::nullopt;
    auto const sample = static_cast<size_t>(d_gaitPhase * static_cast<float>(contact.size()));
    return contact[std::min(sample, contact.size() - 1)];
}

glm::vec3 Player::lockFoot(
    size_t side,
    glm::vec3 const &ball,
    float lift,
    float weight,
    std::optional<bool> planted,
    float dt)
{
    FootLock &lock = d_footLock[side];
    glm::vec3 const moved = lock.seen and dt > 1e-5f ? (ball - lock.last) / dt : glm::vec3(0.0f);
    lock.last = ball;
    lock.seen = true;
    float const speed = glm::length(glm::vec2(moved.x, moved.z));
    // The gait's contact curve says when its foot is down: its planted foot's speed swings
    // with the hips over a stance, too much for a speed threshold. Elsewhere height and speed.
    bool const contact =
        weight > 0.5f and lift < kLockHeight and (planted ? *planted : speed < kLockSpeed);
    glm::vec3 offset = lock.at - ball;
    offset.y = 0.0f;
    if (glm::length(offset) > 2.0f * kMaxLockSlide) // a teleport: let go at once
    {
        lock.held = false;
        lock.blend = 0.0f;
        lock.weight = 0.0f;
    }
    if (lock.held and (not contact or glm::length(offset) > kMaxLockSlide))
        lock.held = false;
    else if (not lock.held and contact)
    {
        lock.held = true;
        // From where the foot is shown now: a lock still fading out hands over without a jump.
        lock.at = ball + lock.weight * offset;
        offset = lock.at - ball;
        offset.y = 0.0f;
    }
    // Taking hold and letting go ease in and out (a smoothstep over time), so the shown foot's
    // speed changes smoothly: an exponential fade would start at full speed and jolt it.
    lock.blend =
        std::clamp(lock.blend + (lock.held ? dt / kLockInTime : -dt / kLockOutTime), 0.0f, 1.0f);
    lock.weight = glm::smoothstep(0.0f, 1.0f, lock.blend);
    return offset * lock.weight;
}

void Player::plantFeet(Pose &pose, SkinnedModel const &model, float dt)
{
    if (not d_tuning.methods.footPlacement or d_emoteWeight >= 1.0f)
    {
        d_footOffset = {};
        d_footNormal = {glm::vec3(0, 1, 0), glm::vec3(0, 1, 0)};
        d_footLock = {};
        return;
    }
    // Terrain IK follows locomotion. Emote contact fitting already places its limbs.
    float const weight = d_wallRunning or d_ledgeMove != LedgeMove::None
        ? 0.0f
        : (1.0f - d_air) * (1.0f - d_slide) * (1.0f - d_reach) * (1.0f - d_emoteWeight);
    glm::mat4 const world = modelMatrix();
    glm::mat3 const toSkeleton = glm::inverse(glm::mat3(world));
    glm::vec3 const up(0.0f, 1.0f, 0.0f);
    float const ground = position().y;
    std::array<std::array<int, 3>, 2> const legs{
        limbChain(model, "leftFoot"), limbChain(model, "rightFoot")};
    if (std::ranges::min(legs[0]) < 0 or std::ranges::min(legs[1]) < 0)
        return;
    std::vector<glm::mat4> nodes;
    computeNodeTransforms(model, pose, nodes);
    // The ground under a point, in the world (the capsule's own ground when nothing is hit).
    auto const groundAt = [&](glm::vec3 point)
    {
        std::optional<RayHit> const hit = d_physics.raycastStatic(
            {point.x, ground + kFootProbe, point.z}, {point.x, ground - kFootProbe, point.z});
        return hit ? hit->point.y : ground;
    };
    std::array<float, 2> lift{};          // the animation's ankle height above the ground under it
    std::array<glm::vec3, 2> slide{};     // in the world: from the animated ankle to its lock
    std::array<glm::vec3, 2> ballWorld{}; // the animated ball, in the world, before the IK
    std::array<int, 2> ballNodes{-1, -1};
    for (size_t side = 0; side != 2; ++side)
    {
        glm::vec3 const ankle(world * nodes[static_cast<size_t>(legs[side][2])][3]);
        int const ballNode = d_balls[side] >= 0 ? d_balls[side] : legs[side][2];
        glm::vec3 const ball(world * nodes[static_cast<size_t>(ballNode)][3]);
        ballWorld[side] = ball;
        ballNodes[side] = ballNode;
        // The foot's own ground, not the capsule's: a foot standing on a step is not lifted
        // above its ground, so its lock and tilt must still engage there.
        float const footGround = std::max(groundAt(ankle), groundAt(ball));
        lift[side] = ankle.y - footGround;
        slide[side] = lockFoot(side, ball, ball.y - footGround, weight, gaitPlanted(side), dt);
        // The ground under the heel and under the ball, where the foot is shown (its lock): the
        // foot rests on the higher, so on a step's edge it stands on the step instead of in it,
        // and lies along both.
        float offset = -kMaxFootOffset;
        glm::vec3 normal(0.0f);
        for (glm::vec3 const &point : {ankle + slide[side], ball + slide[side]})
        {
            std::optional<RayHit> const hit = d_physics.raycastStatic(
                {point.x, ground + kFootProbe, point.z}, {point.x, ground - kFootProbe, point.z});
            offset = std::max(offset, hit ? hit->point.y - ground : 0.0f);
            normal += hit ? hit->normal : up;
        }
        offset = std::clamp(offset, -kMaxFootOffset, kMaxFootOffset);
        float const follow = smoothingFactor(16.0f, dt);
        d_footOffset[side] = glm::mix(d_footOffset[side], offset * weight, follow);
        d_footNormal[side] =
            glm::normalize(glm::mix(d_footNormal[side], glm::normalize(normal), follow));
    }
    if (std::abs(d_footOffset[0]) + std::abs(d_footOffset[1]) < 1e-3f and weight <= 0.0f and
        d_footLock[0].weight <= 0.0f and d_footLock[1].weight <= 0.0f)
        return;
    // The hips drop for the lower foot; the higher one bends its knee to its ground. Only a
    // foot that is on its ground sets the body's height: a swinging foot over a dip would
    // otherwise pull the whole body down with it.
    std::array<float, 2> grounded{};
    for (size_t side = 0; side != 2; ++side)
        grounded[side] = 1.0f - glm::smoothstep(0.1f, 0.35f, lift[side]);
    float const drop =
        std::min({d_footOffset[0] * grounded[0], d_footOffset[1] * grounded[1], 0.0f});
    lowerHips(pose, model, -drop);
    for (size_t side = 0; side != 2; ++side)
    {
        computeNodeTransforms(model, pose, nodes);
        int const foot = legs[side][2];
        glm::vec3 const ankle(nodes[static_cast<size_t>(foot)][3]);
        glm::vec3 const raise =
            toSkeleton * (glm::vec3(0.0f, d_footOffset[side] - drop, 0.0f) + slide[side]);
        if (glm::dot(raise, raise) > 1e-10f)
            reachLimb(pose, model, legs[side], ankle + raise, std::nullopt, 1.0f, kLegSoftness);
        // A foot on the ground lies along it; a lifted one keeps the animation's angle.
        float const planted = weight * grounded[side];
        if (planted <= 0.0f)
            continue;
        glm::quat turn =
            arc(glm::normalize(toSkeleton * up), glm::normalize(toSkeleton * d_footNormal[side]));
        float const angle = glm::angle(turn);
        if (angle > kMaxFootTilt)
            turn = glm::slerp(glm::quat(1.0f, 0.0f, 0.0f, 0.0f), turn, kMaxFootTilt / angle);
        computeNodeTransforms(model, pose, nodes);
        turnNode(pose, nodes, foot, turn, planted);
        // The tilt turns the foot about the ankle, which moves a locked ball. The lock is on
        // the ball, so solve the leg once more for the ball rather than the ankle.
        computeNodeTransforms(model, pose, nodes);
        glm::vec3 const shownBall(world * nodes[static_cast<size_t>(ballNodes[side])][3]);
        glm::vec3 const wantedBall =
            ballWorld[side] + glm::vec3(0.0f, d_footOffset[side], 0.0f) + slide[side];
        glm::vec3 const error = toSkeleton * (wantedBall - shownBall);
        if (glm::dot(error, error) > 1e-6f)
            reachLimb(
                pose,
                model,
                legs[side],
                glm::vec3(nodes[static_cast<size_t>(foot)][3]) + error,
                std::nullopt,
                planted,
                kLegSoftness);
    }
}

void Player::warpStride(Pose &pose, SkinnedModel const &model)
{
    // On the ground in the gaits only: motion matching, jumps, slides and ledges keep theirs.
    float const weight = d_wallRunning or d_ledgeMove != LedgeMove::None or d_emoteWeight > 0.0f
        ? 0.0f
        : (1.0f - d_air) * (1.0f - d_slide) * (1.0f - d_reach) * (1.0f - d_matched);
    float const scale = 1.0f + (d_strideScale - 1.0f) * weight;
    glm::vec3 const motion = velocity();
    glm::vec2 const travel(motion.x, motion.z);
    if (std::abs(scale - 1.0f) < 1e-3f or glm::length(travel) < 0.1f)
        return;
    std::array<std::array<int, 3>, 2> const legs{
        limbChain(model, "leftFoot"), limbChain(model, "rightFoot")};
    auto const hipsBone = model.humanBones.find("hips");
    if (std::ranges::min(legs[0]) < 0 or std::ranges::min(legs[1]) < 0 or
        hipsBone == model.humanBones.end())
        return;
    // In the skeleton's space, where the nodes are; lengths there are metres / rootScale.
    glm::mat4 const world = modelMatrix();
    glm::mat3 const toSkeleton = glm::inverse(glm::mat3(world));
    glm::vec3 const direction = glm::normalize(toSkeleton * glm::vec3(travel.x, 0.0f, travel.y));
    glm::vec3 const up = glm::normalize(toSkeleton * glm::vec3(0.0f, 1.0f, 0.0f));
    float const rootScale = glm::length(glm::vec3(world[1]));
    std::vector<glm::mat4> nodes;
    computeNodeTransforms(model, pose, nodes);
    auto const at = [&](int node) { return glm::vec3(nodes[static_cast<size_t>(node)][3]); };
    glm::vec3 const hips = at(hipsBone->second);
    std::array<glm::vec3, 2> goals{};
    float drop = 0.0f; // skeleton units the hips lower so both legs reach
    for (size_t side = 0; side != 2; ++side)
    {
        glm::vec3 const ankle = at(legs[side][2]);
        goals[side] = ankle + direction * (glm::dot(ankle - hips, direction) * (scale - 1.0f));
        float const length = glm::length(at(legs[side][1]) - at(legs[side][0])) +
            glm::length(ankle - at(legs[side][1]));
        glm::vec3 const toGoal = goals[side] - at(legs[side][0]);
        float const below = -glm::dot(toGoal, up);
        float const across = glm::length(toGoal + below * up);
        float const reach = kLegReach * length;
        float const fits = across < reach ? std::sqrt(reach * reach - across * across) : 0.0f;
        drop = std::max(drop, below - fits);
    }
    // lowerHips takes metres in the world.
    lowerHips(pose, model, std::min(drop * rootScale, kMaxStrideDrop));
    for (size_t side = 0; side != 2; ++side)
        reachLimb(pose, model, legs[side], goals[side], std::nullopt, 1.0f, kLegSoftness);
}

void Player::freezeEmote(std::optional<float> seconds)
{
    if (seconds != d_emoteFrozen)
        d_settleSecondary = seconds.has_value() and d_shown != nullptr;
    d_emoteFrozen = seconds;
}

bool Player::emoteSettled() const
{
    return d_emoteWeight >= 0.999f and d_inertializer.settled(); // a crossfade only nears 1
}

void Player::blendGaits(float speed, float dt)
{
    d_gaitSpeed = glm::mix(d_gaitSpeed, speed, smoothingFactor(10.0f, dt));
    // The gaits from slowest to fastest, with the ground speed at which each keeps its grip.
    float const scale = maxScale(d_model.rootFix);
    std::array<int, 3> gaits{};
    std::array<int, 3> kinds{}; // 0 walk, 1 jog, 2 run
    std::array<float, 3> speeds{};
    size_t count = 0;
    std::array<int, 3> const clips{d_walkClip, d_jogClip, d_runClip};
    for (size_t gait = 0; gait != clips.size(); ++gait)
        if (clips[gait] >= 0 and d_gaitGround[gait] > 0.0f)
        {
            gaits[count] = clips[gait];
            kinds[count] = static_cast<int>(gait);
            speeds[count] = d_tuning.methods.strideWarping
                ? d_gaitGround[gait]
                : d_model.clips[static_cast<size_t>(clips[gait])].speed * scale;
            ++count;
        }
    d_poseA = d_model.restPose;
    if (d_idleClip >= 0)
    {
        AnimationClip const &idle = d_model.clips[static_cast<size_t>(d_idleClip)];
        sampleClip(idle, std::fmod(d_idleTime, std::max(idle.duration, 0.001f)), d_poseA);
    }
    d_gaitPair = {-1, -1};
    if (count == 0)
    {
        d_blended = d_poseA;
        return;
    }

    // The two neighbouring gaits around the current speed, and how far between them it is.
    size_t lower = 0;
    while (lower + 1 < count and speeds[lower + 1] <= d_gaitSpeed)
        ++lower;
    size_t const upper = std::min(lower + 1, count - 1);
    float const between = upper == lower
        ? 0.0f
        : std::clamp((d_gaitSpeed - speeds[lower]) / (speeds[upper] - speeds[lower]), 0.0f, 1.0f);
    auto const stride = [&](size_t gait)
    { return speeds[gait] * d_model.clips[static_cast<size_t>(gaits[gait])].duration; };
    float const step = glm::mix(stride(lower), stride(upper), between);
    // One cycle covers a stride. Below the slowest gait the steps shorten as well as slow down;
    // beyond the fastest they lengthen (with stride warping) as well as speed up.
    float const slowest = speeds[0];
    float const fastest = speeds[count - 1];
    float pace = d_gaitSpeed;
    if (d_gaitSpeed < slowest)
        pace = slowest * std::sqrt(std::max(d_gaitSpeed, 0.0f) / slowest);
    else if (d_gaitSpeed > fastest and d_tuning.methods.strideWarping)
        pace = d_gaitSpeed / std::min(std::pow(d_gaitSpeed / fastest, kStrideShare), kMaxStride);
    d_strideScale = d_tuning.methods.strideWarping and pace > 1e-3f ? d_gaitSpeed / pace : 1.0f;
    d_gaitPhase = std::fmod(d_gaitPhase + dt * pace / std::max(step, 1e-3f), 1.0f);

    auto const sampleGait = [&](size_t gait, Pose &pose)
    {
        AnimationClip const &clip = d_model.clips[static_cast<size_t>(gaits[gait])];
        pose = d_model.restPose;
        sampleClip(clip, d_gaitPhase * clip.duration, pose);
    };
    sampleGait(lower, d_poseB);
    sampleGait(upper, d_poseC);
    blendPoses(d_poseB, d_poseC, between, d_poseB);
    d_gaitPair = {kinds[lower], kinds[upper]};
    d_gaitBetween = between;
    d_gaitShare = std::clamp(d_gaitSpeed / slowest, 0.0f, 1.0f);
    blendPoses(d_poseA, d_poseB, d_gaitShare, d_blended);
}

void Player::updateLegTissue(Pose const &pose, float dt)
{
    glm::vec2 height(0.0f);
    glm::mat4 const world = modelMatrix();
    for (glm::length_t side = 0; side < 2; ++side)
    {
        auto const knee = d_shown->humanBones.find(side == 0 ? "leftLowerLeg" : "rightLowerLeg");
        if (knee == d_shown->humanBones.end())
            return;
        glm::vec4 anchor(0, 0, 0, 1);
        for (int node = knee->second; node >= 0; node = d_shown->parents[static_cast<size_t>(node)])
            anchor = nodeMatrix(pose[static_cast<size_t>(node)]) * anchor;
        height[side] = (world * anchor).y;
    }
    if (dt <= 0.0001f)
        return;
    if (not d_legHistory or dt > 0.1f)
    {
        d_lastLegHeight = height;
        d_lastLegSpeed = glm::vec2(velocity().y);
        d_tissueVelocity = glm::vec2(0);
        d_tissueOffset = glm::vec2(0);
        d_legHistory = true;
        return;
    }
    glm::vec2 const speed = (height - d_lastLegHeight) / dt;
    d_lastLegHeight = height;
    d_tissueVelocity -= glm::clamp(speed - d_lastLegSpeed, -4.0f, 4.0f) * 0.22f;
    d_lastLegSpeed = speed;
    // Exact damped oscillator step after an acceleration impulse. Offsets are world metres.
    constexpr float kDecay = 15.0f;
    constexpr float kFrequency = 23.0f;
    float const sine = std::sin(kFrequency * dt);
    float const cosine = std::cos(kFrequency * dt);
    float const decay = std::exp(-kDecay * dt);
    glm::vec2 const phase = (d_tissueVelocity + kDecay * d_tissueOffset) / kFrequency;
    glm::vec2 const offset = decay * (d_tissueOffset * cosine + phase * sine);
    d_tissueVelocity =
        decay * kFrequency * (phase * cosine - d_tissueOffset * sine) - kDecay * offset;
    d_tissueOffset = glm::clamp(offset, -0.015f, 0.015f);
}

bool Player::hasSoftTissue(SoftTissue part) const
{
    return d_shown != nullptr and d_shown->tissueShapes[static_cast<size_t>(part)];
}

glm::vec2 Player::tissueSize() const
{
    return {
        hasSoftTissue(SoftTissue::Upper) ? tissueGrowth(d_tuning.softTissue.upper) : 0.0f,
        hasSoftTissue(SoftTissue::Lower) ? tissueGrowth(d_tuning.softTissue.lower) : 0.0f};
}

void Player::setAppearance(SkinnedModel const *model, Retarget const *retarget, EmoteFit const *fit)
{
    d_shown = model;
    d_retarget = retarget;
    d_emoteFit = fit;
    d_secondary.reset();
    d_legHistory = false;
    d_tissueOffset = glm::vec2(0.0f);
    d_tissueVelocity = glm::vec2(0.0f);
    measureReach();
    measureGaits();
    animate(0.0f);
}

void Player::measureReach()
{
    float const shown = overheadReach(d_shown ? *d_shown : d_model);
    if (shown <= 0.0f)
        return;
    d_hangDepth = kHangReach * shown;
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
    // Running along a wall: feet against it, body tilted away (as on a steep bank), by rolling
    // about the facing direction.
    glm::vec3 const right(std::cos(d_facingYaw), 0.0f, -std::sin(d_facingYaw));
    float const lean = -kWallLean * glm::dot(d_lean, right);
    glm::mat4 const model = glm::translate(glm::mat4(1.0f), position() + d_wallClearance) *
        glm::rotate(glm::mat4(1.0f), d_facingYaw, {0, 1, 0}) *
        glm::rotate(glm::mat4(1.0f), lean, {0, 0, 1});
    // Squash and stretch, keeping the volume.
    float const stretch = 1.0f + d_squash;
    float const widen = 1.0f / std::sqrt(stretch);
    glm::mat4 const &rootFix = d_shown ? d_shown->rootFix : d_model.rootFix;
    return model * glm::scale(glm::mat4(1.0f), {widen, stretch, widen}) * rootFix;
}

// A gait clip plays in place: its planted foot slides back under the body at the speed the
// body would travel. Measured on the shown character, whose legs may be longer or shorter than
// the mannequin's the clips were made for (the retarget turns joints; it doesn't scale strides).
void Player::measureGaits()
{
    constexpr size_t kSamples = kGaitSamples;
    SkinnedModel const &shown = d_shown and d_retarget ? *d_shown : d_model;
    for (size_t side = 0; side != 2; ++side)
    {
        auto toes = shown.humanBones.find(side == 0 ? "leftToes" : "rightToes");
        if (toes == shown.humanBones.end())
            toes = shown.humanBones.find(side == 0 ? "leftFoot" : "rightFoot");
        d_balls[side] = toes == shown.humanBones.end() ? -1 : toes->second;
    }
    std::array<int, 2> const &feet = d_balls;
    std::array<int, 3> const gaits{d_walkClip, d_jogClip, d_runClip};
    std::vector<glm::mat4> nodes;
    for (size_t gait = 0; gait != gaits.size(); ++gait)
    {
        int const clip = gaits[gait];
        d_gaitGround[gait] = 0.0f;
        d_gaitContact[gait] = {};
        if (clip < 0)
            continue;
        AnimationClip const &motion = d_model.clips[static_cast<size_t>(clip)];
        d_gaitGround[gait] = motion.speed * maxScale(d_model.rootFix); // the fallback
        if (std::ranges::min(feet) < 0 or motion.duration <= 0.0f)
            continue;
        float const step = motion.duration / static_cast<float>(kSamples);
        std::array<std::vector<glm::vec3>, 2> track;
        for (size_t sample = 0; sample != kSamples; ++sample)
        {
            Pose source = d_model.restPose;
            sampleClip(motion, static_cast<float>(sample) * step, source);
            Pose const pose =
                &shown == &d_model ? source : d_retarget->apply(d_model, shown, source, 0.0f, 0.0f);
            computeNodeTransforms(shown, pose, nodes);
            for (size_t side = 0; side != 2; ++side)
                track[side].emplace_back(shown.rootFix * nodes[static_cast<size_t>(feet[side])][3]);
        }
        // Planted: low, and nearly still once the body moves at the ground speed (the clip
        // plays in place; the character faces +z after the root fix). The ground speed is the
        // planted feet's median speed back, so the two are found together, starting from the
        // clip's own.
        std::array<float, 2> lowest{};
        std::array<float, 2> lifted{};
        for (size_t side = 0; side != 2; ++side)
        {
            auto const [low, high] = std::ranges::minmax(
                track[side], {}, [](glm::vec3 const &point) { return point.y; });
            lowest[side] = low.y;
            lifted[side] = high.y - low.y;
        }
        auto const back = [&](size_t side, size_t sample)
        {
            glm::vec3 const &before = track[side][(sample + kSamples - 1) % kSamples];
            glm::vec3 const &after = track[side][(sample + 1) % kSamples];
            return glm::vec2(after.x - before.x, before.z - after.z) / (2.0f * step);
        };
        float ground = d_gaitGround[gait];
        for (int round = 0; round != kStanceRounds; ++round)
        {
            std::vector<float> stance; // speeds back of the planted feet
            for (size_t side = 0; side != 2; ++side)
            {
                std::vector<bool> &contact = d_gaitContact[gait][side];
                contact.assign(kSamples, false);
                float const low =
                    lowest[side] + std::max(kStanceHeight, kStanceShare * lifted[side]);
                float const still = std::max(kStillSpeed, kStillShare * ground);
                for (size_t sample = 0; sample != kSamples; ++sample)
                {
                    glm::vec2 const moving = back(side, sample);
                    // In the world: the in-place motion plus the body's.
                    glm::vec2 const world(moving.x, ground - moving.y);
                    if (track[side][sample].y > low or glm::length(world) > still)
                        continue;
                    contact[sample] = true;
                    stance.push_back(moving.y);
                }
            }
            if (stance.size() < 4)
                break;
            auto const middle = stance.begin() + static_cast<std::ptrdiff_t>(stance.size() / 2);
            std::ranges::nth_element(stance, middle);
            ground = *middle;
        }
        d_gaitGround[gait] = ground;
        // A stance the speed test breaks for a moment (the hips swing over it) is one stance.
        for (std::vector<bool> &contact : d_gaitContact[gait])
            for (size_t sample = 0; sample != kSamples and not contact.empty(); ++sample)
            {
                if (not contact[sample] or contact[(sample + 1) % kSamples])
                    continue;
                for (size_t gap = 2; gap <= kStanceGap + 1; ++gap)
                    if (contact[(sample + gap) % kSamples])
                    {
                        for (size_t fill = 1; fill != gap; ++fill)
                            contact[(sample + fill) % kSamples] = true;
                        break;
                    }
            }
    }
}

void Player::teleport(glm::vec3 position)
{
    d_previousPosition = position;
    d_character->SetPosition(JPH::RVec3(toJolt(position)));
    d_character->SetLinearVelocity(JPH::Vec3::sZero());
    d_ledgeMove = LedgeMove::None;
    d_reach = 0.0f;
    d_secondary.reset();
    d_legHistory = false;
    d_tissueOffset = glm::vec2(0.0f);
    d_tissueVelocity = glm::vec2(0.0f);
    d_animationYaw = d_facingYaw;
}

} // namespace grphx
