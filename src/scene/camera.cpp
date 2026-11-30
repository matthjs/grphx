#include "scene/camera.hpp"

#include <SDL3/SDL_scancode.h>
#include <glm/gtc/matrix_transform.hpp>

#include <algorithm>
#include <cmath>

namespace grphx {

glm::vec3 FlyCamera::forward() const {
    const float yaw = glm::radians(yawDegrees);
    const float pitch = glm::radians(pitchDegrees);
    return {std::sin(yaw) * std::cos(pitch), std::sin(pitch), -std::cos(yaw) * std::cos(pitch)};
}

glm::vec3 FlyCamera::right() const { return glm::normalize(glm::cross(forward(), glm::vec3(0, 1, 0))); }

glm::mat4 FlyCamera::view() const { return glm::lookAt(position, position + forward(), glm::vec3(0, 1, 0)); }

glm::mat4 FlyCamera::projection(float aspect) const {
    // Infinite reverse-Z perspective: depth 1 at the near plane, approaching 0 at infinity.
    // Floating point has far more precision near 0, which keeps distant hills free of z-fighting.
    // The Y axis is flipped because Vulkan's clip space points down.
    const float f = 1.0f / std::tan(glm::radians(fovDegrees) * 0.5f);
    glm::mat4 m(0.0f);
    m[0][0] = f / aspect;
    m[1][1] = -f;
    m[2][3] = -1.0f;
    m[3][2] = nearPlane;
    return m;
}

void FlyCamera::look(float mouseDeltaX, float mouseDeltaY) {
    yawDegrees += mouseDeltaX * lookSensitivity;
    pitchDegrees = std::clamp(pitchDegrees - mouseDeltaY * lookSensitivity, -89.0f, 89.0f);
}

void FlyCamera::move(const bool* keys, float deltaSeconds) {
    glm::vec3 direction(0.0f);
    if (keys[SDL_SCANCODE_W]) direction += forward();
    if (keys[SDL_SCANCODE_S]) direction -= forward();
    if (keys[SDL_SCANCODE_D]) direction += right();
    if (keys[SDL_SCANCODE_A]) direction -= right();
    if (keys[SDL_SCANCODE_E] || keys[SDL_SCANCODE_SPACE]) direction.y += 1.0f;
    if (keys[SDL_SCANCODE_Q] || keys[SDL_SCANCODE_LCTRL]) direction.y -= 1.0f;
    if (glm::dot(direction, direction) < 1e-6f)
        return;
    const float speed = moveSpeed * (keys[SDL_SCANCODE_LSHIFT] ? 4.0f : 1.0f);
    position += glm::normalize(direction) * speed * deltaSeconds;
}

} // namespace grphx
