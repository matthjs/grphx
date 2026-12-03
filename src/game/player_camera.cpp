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

void PlayerCamera::adjustHeight(float mouseDeltaY)
{
    setHeightOffset(d_heightOffset - mouseDeltaY * d_settings.heightSensitivity);
}

void PlayerCamera::resetHeight()
{
    setHeightOffset(0.0f);
}

void PlayerCamera::setHeightOffset(float offset)
{
    d_heightOffset = std::clamp(offset, d_settings.minHeightOffset, d_settings.maxHeightOffset);
}

void PlayerCamera::turn(float yawDegrees)
{
    d_yawDegrees += yawDegrees;
}

namespace
{

constexpr float kFirstPersonDistance = 0.6f; // below this the camera is inside the head
constexpr float kSnapToFirstPerson = 0.9f;   // zooming in past this goes all the way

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
    // The height offset is a third-person control: it fades out as the camera reaches the head.
    d_smoothedHeightOffset =
        glm::mix(d_smoothedHeightOffset, d_heightOffset, smoothingFactor(12.0f, dt));
    float const heightOffset = d_smoothedHeightOffset * (1.0f - closeness);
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

    // Pull the camera in when something is between it and the player. The height offset is
    // part of the ray, so a raised or lowered camera still cannot enter terrain or objects.
    glm::vec3 const forward = directionFromAngles(d_yawDegrees, d_pitchDegrees);
    glm::vec3 const desired =
        d_smoothedTarget - forward * d_distance + glm::vec3(0.0f, heightOffset, 0.0f);
    glm::vec3 position = d_smoothedTarget;
    glm::vec3 const toCamera = desired - d_smoothedTarget;
    float const length = glm::length(toCamera);
    if (length > 1e-4f)
    {
        float const hit = physics.raycast(d_smoothedTarget, desired);
        position += toCamera / length * std::max(0.0f, length * hit - 0.25f);
        // Once the ground stops a lowered camera, stop the offset too. Otherwise further input
        // winds it past the ground, and raising the camera does nothing until that unwinds.
        if (hit < 1.0f and d_heightOffset < d_smoothedHeightOffset)
            d_heightOffset = d_smoothedHeightOffset;
    }

    // Third person aims at the player so raising the camera looks down; first person looks
    // along the view direction from the head.
    glm::vec3 const focus = glm::mix(d_smoothedTarget, position + forward, closeness);

    d_view = {
        position,
        // Wall running tilts the view away from the wall.
        glm::lookAt(
            position, focus, glm::normalize(glm::vec3(0, 1, 0) + player.wallLean() * 0.15f)),
        d_currentFov,
        0.05f};
}

} // namespace grphx
