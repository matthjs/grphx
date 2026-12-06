#include "anim/inertializer.hpp"

#include <glm/gtc/quaternion.hpp>

#include <algorithm>
#include <cmath>
#include <numbers>

namespace grphx
{

namespace
{

constexpr float kSettledHalfLives = 6.0f; // after this many half-lives the offset is < 2%

// A rotation as its axis times its angle (the quaternion logarithm, doubled), the short way.
glm::vec3 toScaledAxis(glm::quat rotation)
{
    if (rotation.w < 0.0f)
        rotation = -rotation;
    glm::vec3 const axis(rotation.x, rotation.y, rotation.z);
    float const sine = glm::length(axis);
    if (sine < 1e-7f)
        return 2.0f * axis; // small angles: the vector part is half the scaled axis
    return axis * (2.0f * std::atan2(sine, rotation.w) / sine);
}

glm::quat fromScaledAxis(glm::vec3 const &scaled)
{
    float const angle = glm::length(scaled);
    if (angle < 1e-7f)
        return glm::normalize(glm::quat(1.0f, 0.5f * scaled.x, 0.5f * scaled.y, 0.5f * scaled.z));
    return glm::angleAxis(angle, scaled / angle);
}

// One step of a critically damped spring pulling `value` to zero (Holden's form: exact for
// any step length, so a long frame doesn't overshoot).
void decay(glm::vec3 &value, glm::vec3 &rate, float halfLife, float dt)
{
    // Half of the damping 4 ln 2 / h that halves the offset every h seconds.
    float const damping = 2.0f * std::numbers::ln2_v<float> / std::max(halfLife, 1e-4f);
    glm::vec3 const jerk = rate + value * damping;
    float const fade = std::exp(-damping * dt);
    value = fade * (value + jerk * dt);
    rate = fade * (rate - jerk * damping * dt);
}

} // namespace

void Inertializer::transition(float halfLife)
{
    d_halfLife = halfLife;
    d_pending = not d_last.empty();
}

void Inertializer::reset()
{
    d_offsets.clear();
    d_last.clear();
    d_lastSpin.clear();
    d_lastVelocity.clear();
    d_entered.clear();
    d_remaining = 0.0f;
    d_pending = false;
    d_measuring = false;
}

void Inertializer::start(Pose const &pose, float dt)
{
    d_offsets.assign(pose.size(), Offset{});
    for (size_t idx = 0; idx != pose.size(); ++idx)
    {
        Offset &offset = d_offsets[idx];
        // What turns the new pose into where the old one would be now (it kept moving); this
        // fades out from here.
        glm::quat const old = fromScaledAxis(d_lastSpin[idx] * dt) * d_last[idx].rotation;
        offset.rotation = toScaledAxis(old * glm::inverse(pose[idx].rotation));
        offset.translation =
            d_last[idx].translation + d_lastVelocity[idx] * dt - pose[idx].translation;
        // The offset's rate is the old motion's less the new one's; the new one's is measured
        // next frame (see measure).
        offset.spin = d_lastSpin[idx];
        offset.velocity = d_lastVelocity[idx];
    }
    d_entered = pose;
    d_measuring = true;
    d_remaining = kSettledHalfLives * d_halfLife;
    d_pending = false;
}

void Inertializer::measure(Pose const &pose, float dt)
{
    d_measuring = false;
    if (dt <= 1e-5f or d_entered.size() != pose.size())
        return;
    for (size_t idx = 0; idx != pose.size(); ++idx)
    {
        d_offsets[idx].spin -=
            toScaledAxis(pose[idx].rotation * glm::inverse(d_entered[idx].rotation)) / dt;
        d_offsets[idx].velocity -= (pose[idx].translation - d_entered[idx].translation) / dt;
    }
}

void Inertializer::apply(Pose &pose, float dt)
{
    if (pose.size() != d_last.size())
    {
        reset();
        remember(pose, dt);
        return;
    }
    if (d_pending)
    {
        start(pose, dt);
        for (size_t idx = 0; idx != pose.size(); ++idx)
        {
            pose[idx].rotation = fromScaledAxis(d_offsets[idx].rotation) * pose[idx].rotation;
            pose[idx].translation += d_offsets[idx].translation;
        }
        remember(pose, dt);
        return;
    }
    if (d_measuring)
        measure(pose, dt);
    if (d_remaining > 0.0f)
    {
        d_remaining -= dt;
        for (size_t idx = 0; idx != pose.size(); ++idx)
        {
            Offset &offset = d_offsets[idx];
            decay(offset.rotation, offset.spin, d_halfLife, dt);
            decay(offset.translation, offset.velocity, d_halfLife, dt);
            pose[idx].rotation = fromScaledAxis(offset.rotation) * pose[idx].rotation;
            pose[idx].translation += offset.translation;
        }
    }
    remember(pose, dt);
}

void Inertializer::remember(Pose const &pose, float dt)
{
    bool const measured = d_last.size() == pose.size() and dt > 1e-5f;
    d_lastSpin.resize(pose.size(), glm::vec3(0.0f));
    d_lastVelocity.resize(pose.size(), glm::vec3(0.0f));
    for (size_t idx = 0; measured and idx != pose.size(); ++idx)
    {
        d_lastSpin[idx] =
            toScaledAxis(pose[idx].rotation * glm::inverse(d_last[idx].rotation)) / dt;
        d_lastVelocity[idx] = (pose[idx].translation - d_last[idx].translation) / dt;
    }
    d_last = pose;
}

} // namespace grphx
