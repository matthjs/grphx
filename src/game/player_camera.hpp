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
    float maxDistance = 12.0f;
    float zoomStep = 0.15f;      // fraction of the distance per scroll wheel notch
    float targetHeight = 1.45f;  // look-at point above the feet in third person
    float eyeHeight = 1.6f;      // camera height in first person
    float fovDegrees = 70.0f;
    float speedFovBoost = 12.0f; // extra FOV at full sprint: sells the speed
    float lookSensitivity = 0.12f;
};

// Orbit camera that follows the player. Zooming all the way in converges to first person.
class PlayerCamera
{
    PlayerCameraSettings d_settings;
    float                d_yawDegrees = 180.0f;
    float                d_pitchDegrees = -12.0f;
    float                d_targetDistance = 5.0f; // where the zoom is heading
    float                d_distance = 5.0f;       // smoothed distance actually used
    float                d_lastThirdPersonDistance = 5.0f;
    glm::vec3            d_smoothedTarget{0.0f};
    bool                 d_initialized = false;
    float                d_currentFov = 70.0f;
    CameraView           d_view;

    public:
        void look(float mouseDeltaX, float mouseDeltaY);
        void turn(float yawDegrees);
        // Scroll wheel: positive zooms in.
        void zoom(float notches);
        // Trackpad pinch: scale > 1 zooms in, by the same amount the fingers spread.
        void pinch(float scale);
        void toggleFirstPerson();
        void setDistance(float distance);
        void update(float deltaSeconds, Player const &player, Physics const &physics);

        // Close enough that the camera is in the head: hide the body, face the camera direction.
        bool firstPerson() const;
        float distance() const { return d_targetDistance; }
        float yawDegrees() const { return d_yawDegrees; }
        CameraView cameraView() const { return d_view; }
        PlayerCameraSettings &settings() { return d_settings; }
        PlayerCameraSettings const &settings() const { return d_settings; }
};

} // namespace grphx
