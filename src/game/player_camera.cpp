#include "game/player_camera.hpp"

#include "core/smoothing.hpp"

#include <glm/gtc/matrix_transform.hpp>

#include <algorithm>

namespace grphx
{

void PlayerCamera::look(float mouseDeltaX, float mouseDeltaY)
{
    d_yawDegrees += mouseDeltaX * d_settings.lookSensitivity;
    d_pitchDegrees =
        std::clamp(d_pitchDegrees - mouseDeltaY * d_settings.lookSensitivity, -80.0f, 70.0f);
}

void PlayerCamera::turn(float yawDegrees)
{
    d_yawDegrees += yawDegrees;
}

void PlayerCamera::update(float dt, Player const &player, Physics const &physics)
{
    glm::vec3 const feet = player.position();
    glm::vec3 const target = feet + glm::vec3(0, d_settings.targetHeight, 0);
    if (not d_initialized)
    {
        d_smoothedTarget = target;
        d_currentFov = d_settings.fovDegrees;
        d_initialized = true;
    }
    // Follow exactly horizontally, smooth vertically (hides small steps and landings).
    d_smoothedTarget = {
        target.x, glm::mix(d_smoothedTarget.y, target.y, smoothingFactor(12.0f, dt)), target.z};

    float const speedFraction =
        std::clamp(player.horizontalSpeed() / player.tuning().sprintSpeed, 0.0f, 1.0f);
    d_currentFov = glm::mix(
        d_currentFov,
        d_settings.fovDegrees + d_settings.speedFovBoost * speedFraction * speedFraction,
        smoothingFactor(4.0f, dt));

    glm::vec3 const forward = directionFromAngles(d_yawDegrees, d_pitchDegrees);
    glm::vec3 position;
    if (d_settings.firstPerson)
        position = feet + glm::vec3(0, d_settings.eyeHeight, 0);
    else
    {
        // Pull the camera in when something is between it and the player.
        glm::vec3 const desired = d_smoothedTarget - forward * d_settings.distance;
        float const hit = physics.raycast(d_smoothedTarget, desired);
        float const actualDistance = std::max(0.4f, d_settings.distance * hit - 0.25f);
        position = d_smoothedTarget - forward * actualDistance;
    }
    d_view = {
        position,
        glm::lookAt(position, position + forward, glm::vec3(0, 1, 0)),
        d_currentFov,
        0.05f};
}

} // namespace grphx
