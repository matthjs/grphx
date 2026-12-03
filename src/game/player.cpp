#include "game/player.hpp"

#include "anim/body_colliders.hpp"
#include "core/smoothing.hpp"

#include <Jolt/Physics/Collision/Shape/CapsuleShape.h>
#include <Jolt/Physics/Collision/Shape/RotatedTranslatedShape.h>

#include <glm/gtc/constants.hpp>
#include <glm/gtc/matrix_transform.hpp>

#include <algorithm>
#include <array>
#include <cmath>

namespace grphx
{

namespace
{

constexpr float kCapsuleRadius = 0.35f;
constexpr float kCapsuleHalfHeight =
    0.55f;                              // cylinder part; total height = 2 * (0.55 + 0.35) = 1.8 m
constexpr float kWallReach = 0.4f;      // beyond the capsule: how close a wall must be
constexpr float kWallSteepness = 0.35f; // a wall's normal may tilt up or down at most this much
constexpr float kWallLean = 0.35f;      // radians the model tilts away from a wall it runs along
constexpr float kWallSlideClearance = 0.15f; // the model's extra distance from a wall it slides
                                             // down, so the jump pose's heels stay out of it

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

    d_previousPosition = position();
    d_character->UpdateGroundVelocity();
    JPH::Vec3 const current = d_character->GetLinearVelocity();
    JPH::Vec3 const groundVelocity = d_character->GetGroundVelocity();
    bool const onGround =
        d_character->GetGroundState() == JPH::CharacterVirtual::EGroundState::OnGround;
    bool const standing = onGround and current.GetY() - groundVelocity.GetY() < 0.1f;
    JPH::Vec3 const gravity = d_physics.system().GetGravity() * d_tuning.gravityScale;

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
        horizontal = walkVelocity(horizontal, desired, dt);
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
    else if (d_wallSliding) // back to the wall, ready to kick off it
        targetYaw = std::atan2(d_wallNormal.x, d_wallNormal.z);
    else if (glm::length(horizontal) > 0.5f)
        targetYaw = std::atan2(horizontal.x, horizontal.z);
    d_facingYaw = wrapAngle(
        d_facingYaw + wrapAngle(targetYaw - d_facingYaw) * smoothingFactor(d_tuning.turnSpeed, dt));

    updateSquash(onGround, current.GetY(), dt);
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
    // Steer towards the input, but never slow down below the current speed: jumps keep momentum.
    float const speed = glm::length(horizontal);
    if (glm::length(desired) < 0.1f)
        return horizontal;
    glm::vec3 const steered = horizontal + glm::normalize(desired) * d_tuning.airControl * dt;
    float const limit = std::max(speed, glm::length(desired));
    return glm::length(steered) > limit ? glm::normalize(steered) * limit : steered;
}

void Player::animate(float dt)
{
    float const speed = horizontalSpeed();

    // Running along a wall plays the run cycle, like running on the ground.
    bool const footing = grounded() or d_wallRunning;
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
    d_motion.update(
        d_poseB,
        d_model,
        d_poseD,
        travel,
        local(d_motionIntent),
        dt,
        footing and not d_sliding and matched > 0.0f);
    if (matched > 0.0f)
    {
        d_poseC = d_blended;
        blendPoses(d_poseC, d_poseB, matched, d_blended);
    }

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

    if (d_landWeight > 0.0f and d_landClip >= 0)
    {
        float const phase = d_landTime / clipDuration(d_landClip);
        float const weight = d_landWeight * glm::smoothstep(0.0f, 0.14f, phase) *
            (1.0f - glm::smoothstep(0.28f, 1.0f, phase));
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

    d_slide = glm::mix(
        d_slide,
        d_sliding and grounded() ? 1.0f : 0.0f,
        smoothingFactor(d_sliding ? 14.0f : 8.0f, dt));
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

    if (not d_shown or not d_retarget)
    {
        computePalette(d_model, d_blended, d_palette);
        return;
    }
    // Locomotion uses outfit clearance. Jump and slide keep their authored arm gestures.
    float const clearance = (1.0f - d_air) * (1.0f - d_slide);
    Pose pose = d_retarget->apply(d_model, *d_shown, d_blended, 0.0f, d_gazeYaw);
    updateLegTissue(pose, dt);
    d_springBones.update(pose, *d_shown, modelMatrix(), dt, d_tuning.secondaryMotion);
    d_retarget->clearOutfit(pose, *d_shown, clearance);
    computePalette(*d_shown, pose, d_palette);
}

void Player::blendGaits(float speed, float dt)
{
    d_gaitSpeed = glm::mix(d_gaitSpeed, speed, smoothingFactor(10.0f, dt));
    // The gaits from slowest to fastest, with the ground speed at which each keeps its grip.
    float const scale = maxScale(d_model.rootFix);
    std::array<int, 3> gaits{};
    std::array<float, 3> speeds{};
    size_t count = 0;
    for (int const clip : {d_walkClip, d_jogClip, d_runClip})
        if (clip >= 0 and d_model.clips[static_cast<size_t>(clip)].speed > 0.0f)
        {
            gaits[count] = clip;
            speeds[count] = d_model.clips[static_cast<size_t>(clip)].speed * scale;
            ++count;
        }
    d_poseA = d_model.restPose;
    if (d_idleClip >= 0)
    {
        AnimationClip const &idle = d_model.clips[static_cast<size_t>(d_idleClip)];
        sampleClip(idle, std::fmod(d_idleTime, std::max(idle.duration, 0.001f)), d_poseA);
    }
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
    // One cycle covers a stride. Below the slowest gait the steps shorten as well as slow down.
    float const slowest = speeds[0];
    float const pace = d_gaitSpeed < slowest
        ? slowest * std::sqrt(std::max(d_gaitSpeed, 0.0f) / slowest)
        : d_gaitSpeed;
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
    blendPoses(d_poseA, d_poseB, std::clamp(d_gaitSpeed / slowest, 0.0f, 1.0f), d_blended);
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

void Player::setAppearance(SkinnedModel const *model, Retarget const *retarget)
{
    d_shown = model;
    d_retarget = retarget;
    d_springBones.reset();
    d_legHistory = false;
    d_tissueOffset = glm::vec2(0.0f);
    d_tissueVelocity = glm::vec2(0.0f);
    animate(0.0f);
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

void Player::teleport(glm::vec3 position)
{
    d_previousPosition = position;
    d_character->SetPosition(JPH::RVec3(toJolt(position)));
    d_character->SetLinearVelocity(JPH::Vec3::sZero());
    d_springBones.reset();
    d_legHistory = false;
    d_tissueOffset = glm::vec2(0.0f);
    d_tissueVelocity = glm::vec2(0.0f);
    d_animationYaw = d_facingYaw;
}

} // namespace grphx
