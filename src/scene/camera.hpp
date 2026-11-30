#pragma once

#include <glm/glm.hpp>

namespace grphx
{

// Infinite reverse-Z perspective: depth 1 at the near plane, approaching 0 at infinity.
// Floating point has far more precision near 0, which keeps distant hills free of z-fighting.
glm::mat4 infiniteReverseZ(float fovDegrees, float aspect, float nearPlane);
// Yaw 0 looks down -Z; positive yaw turns right. Positive pitch looks up.
glm::vec3 directionFromAngles(float yawDegrees, float pitchDegrees);

// What the renderer needs from whichever camera is active.
struct CameraView
{
    glm::vec3 position{0.0f};
    glm::mat4 view{1.0f};
    float     fovDegrees = 70.0f;
    float     nearPlane = 0.05f;
};

// Free-flying camera (dev mode, Tab).
struct FlyCamera
{
    glm::vec3 position{0.0f, 20.0f, 30.0f};
    float     yawDegrees = 0.0f;
    float     pitchDegrees = -20.0f;
    float     fovDegrees = 70.0f;
    float     moveSpeed = 12.0f;
    float     lookSensitivity = 0.12f;

    glm::vec3 forward() const { return directionFromAngles(yawDegrees, pitchDegrees); }
    glm::vec3 right() const;
    CameraView cameraView() const;

    void look(float mouseDeltaX, float mouseDeltaY);
    // keyboardState: SDL_GetKeyboardState() result.
    void move(bool const *keyboardState, float deltaSeconds);
};

} // namespace grphx
