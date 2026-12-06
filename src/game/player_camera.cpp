#include "game/player_camera.hpp"

#include "core/smoothing.hpp"

#include <glm/gtc/matrix_transform.hpp>

#include <algorithm>
#include <cmath>

namespace grphx
{

void PlayerCamera::look(float mouseDeltaX, float mouseDeltaY)
{
    d_yawDegrees += mouseDeltaX * d_settings.lookSensitivity;
    d_pitchDegrees =
        std::clamp(d_pitchDegrees - mouseDeltaY * d_settings.lookSensitivity, -80.0f, 70.0f);
}

void PlayerCamera::pan(float mouseDeltaX, float mouseDeltaY)
{
    setPan(d_pan + glm::vec2(mouseDeltaX, -mouseDeltaY) * d_settings.panSensitivity);
}

void PlayerCamera::resetPan()
{
    setPan(glm::vec2(0.0f));
}

void PlayerCamera::setPan(glm::vec2 const &offset)
{
    d_pan = {
        std::clamp(offset.x, -d_settings.maxPanSideways, d_settings.maxPanSideways),
        std::clamp(offset.y, d_settings.minPanHeight, d_settings.maxPanHeight)};
}

void PlayerCamera::turn(float yawDegrees)
{
    d_yawDegrees += yawDegrees;
}

void PlayerCamera::setPitch(float degrees)
{
    d_pitchDegrees = std::clamp(degrees, -80.0f, 70.0f); // the same range as look()
}

namespace
{

constexpr float kFirstPersonDistance = 0.6f; // below this the camera is inside the head
constexpr float kSnapToFirstPerson = 0.7f;   // zooming in past this goes all the way

} // namespace

void PlayerCamera::zoom(float notches)
{
    float distance = d_targetDistance * std::pow(1.0f - d_settings.zoomStep, notches);
    if (notches > 0.0f and distance < kSnapToFirstPerson)
        distance = 0.0f;
    else if (notches < 0.0f and d_targetDistance == 0.0f)
        distance = kSnapToFirstPerson + 0.3f; // zooming out of first person
    setDistance(distance);
}

void PlayerCamera::pinch(float scale)
{
    if (scale > 0.0f)
        zoom(std::log(scale) / -std::log(1.0f - d_settings.zoomStep)); // distance divided by scale
}

void PlayerCamera::toggleFirstPerson()
{
    setDistance(d_targetDistance > 0.0f ? 0.0f : d_lastThirdPersonDistance);
}

void PlayerCamera::setDistance(float distance)
{
    d_targetDistance = std::clamp(distance, 0.0f, d_settings.maxDistance);
    if (d_targetDistance >= kSnapToFirstPerson)
        d_lastThirdPersonDistance = d_targetDistance;
}

bool PlayerCamera::firstPerson() const
{
    return d_distance < kFirstPersonDistance;
}

void PlayerCamera::update(
    float dt, Player const &player, Physics const &physics, glm::vec3 const &feet)
{
    d_distance = glm::mix(d_distance, d_targetDistance, smoothingFactor(10.0f, dt));
    if (std::abs(d_distance - d_targetDistance) < 0.001f)
        d_distance = d_targetDistance;

    // The pivot slides from the third-person look-at point to eye height as the camera closes in.
    float const closeness = 1.0f - std::clamp(d_distance / 1.5f, 0.0f, 1.0f);
    // The pan is a third-person control: it fades out as the camera reaches the head.
    d_smoothedPan = glm::mix(d_smoothedPan, d_pan, smoothingFactor(12.0f, dt));
    glm::vec2 const pan = d_smoothedPan * (1.0f - closeness);
    float const pivotHeight = glm::mix(d_settings.targetHeight, d_settings.eyeHeight, closeness) *
        (1.0f - 0.4f * player.slideAmount());

    glm::vec3 const target = feet + glm::vec3(0, pivotHeight, 0);
    if (not d_initialized)
    {
        d_smoothedTarget = target;
        d_currentFov = d_settings.fovDegrees;
        d_initialized = true;
    }
    if (d_dropIn > 0.0f)
    {
        d_smoothedTarget = target + glm::vec3(0.0f, d_dropIn, 0.0f);
        d_dropIn = 0.0f;
    }
    // Follow exactly horizontally, smooth vertically (hides small steps and landings); no
    // smoothing in first person, where any lag is felt directly.
    float const verticalFollow = smoothingFactor(glm::mix(12.0f, 60.0f, closeness), dt);
    d_smoothedTarget = {target.x, glm::mix(d_smoothedTarget.y, target.y, verticalFollow), target.z};

    float const speedFraction =
        std::clamp(player.horizontalSpeed() / player.tuning().sprintSpeed, 0.0f, 1.0f);
    d_currentFov = glm::mix(
        d_currentFov,
        d_settings.fovDegrees + d_settings.speedFovBoost * speedFraction * speedFraction,
        smoothingFactor(4.0f, dt));

    // The pan slides the pivot along the camera's horizontal right and world up, so it moves the
    // camera without turning it. A ray keeps the panned pivot out of terrain and objects.
    glm::vec3 const forward = directionFromAngles(d_yawDegrees, d_pitchDegrees);
    glm::vec3 const right = glm::normalize(glm::vec3(-forward.z, 0.0f, forward.x));
    glm::vec3 const toPivot = right * pan.x + glm::vec3(0.0f, pan.y, 0.0f);
    glm::vec3 pivot = d_smoothedTarget;
    float const panLength = glm::length(toPivot);
    if (panLength > 1e-4f)
    {
        float const hit = physics.raycast(d_smoothedTarget, d_smoothedTarget + toPivot);
        pivot += toPivot / panLength * std::max(0.0f, panLength * hit - 0.25f);
        // Once something stops the pan, stop the input too. Otherwise further input winds it
        // past the obstacle, and panning back does nothing until that unwinds.
        if (hit < 1.0f)
            for (glm::length_t axis = 0; axis < 2; ++axis)
                if (std::abs(d_pan[axis]) > std::abs(d_smoothedPan[axis]))
                    d_pan[axis] = d_smoothedPan[axis];
    }

    // Pull the camera in when something is between it and the pivot.
    glm::vec3 position = pivot;
    if (d_distance > 1e-4f)
    {
        float const hit = physics.raycast(pivot, pivot - forward * d_distance);
        position -= forward * std::max(0.0f, d_distance * hit - 0.25f);
    }
    glm::vec3 const focus = position + forward;

    d_view = {
        position,
        // Wall running tilts the view away from the wall.
        glm::lookAt(
            position, focus, glm::normalize(glm::vec3(0, 1, 0) + player.wallLean() * 0.15f)),
        d_currentFov,
        0.05f};
}

} // namespace grphx
