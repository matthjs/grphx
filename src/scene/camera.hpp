#pragma once

#include <glm/glm.hpp>

namespace grphx {

// Free-flying camera (dev mode). Later the game camera follows the player instead.
struct FlyCamera {
    glm::vec3 position{0.0f, 3.0f, 10.0f};
    float yawDegrees = 0.0f;    // 0 = looking down -Z
    float pitchDegrees = -10.0f;
    float fovDegrees = 70.0f;
    float nearPlane = 0.05f;    // no far plane: infinite reverse-Z projection
    float moveSpeed = 8.0f;
    float lookSensitivity = 0.12f;

    glm::vec3 forward() const;
    glm::vec3 right() const;
    glm::mat4 view() const;
    glm::mat4 projection(float aspect) const;

    void look(float mouseDeltaX, float mouseDeltaY);
    // keyboardState: SDL_GetKeyboardState() result.
    void move(const bool* keyboardState, float deltaSeconds);
};

} // namespace grphx
