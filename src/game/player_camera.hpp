#pragma once

#include "game/player.hpp"
#include "physics/physics.hpp"
#include "scene/camera.hpp"

#include <glm/glm.hpp>

namespace grphx
{

// Tweakable values of the player camera.
struct PlayerCameraSettings
{
    float distance = 5.0f;
    float targetHeight = 1.45f;  // look-at point above the feet
    float eyeHeight = 1.6f;      // first-person camera height
    float fovDegrees = 70.0f;
    float speedFovBoost = 12.0f; // extra FOV at full sprint: sells the speed
    float lookSensitivity = 0.12f;
    bool  firstPerson = false;
};

// Third-person orbit camera that follows the player, with a first-person mode.
class PlayerCamera
{
    PlayerCameraSettings d_settings;
    float                d_yawDegrees = 180.0f;
    float                d_pitchDegrees = -12.0f;
    glm::vec3            d_smoothedTarget{0.0f};
    bool                 d_initialized = false;
    float                d_currentFov = 70.0f;
    CameraView           d_view;

    public:
        void look(float mouseDeltaX, float mouseDeltaY);
        void turn(float yawDegrees);
        void update(float deltaSeconds, Player const &player, Physics const &physics);

        float yawDegrees() const { return d_yawDegrees; }
        CameraView cameraView() const { return d_view; }
        PlayerCameraSettings &settings() { return d_settings; }
        PlayerCameraSettings const &settings() const { return d_settings; }
};

} // namespace grphx
