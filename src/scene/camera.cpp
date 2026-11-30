#include "scene/camera.hpp"

#include <SDL3/SDL_scancode.h>
#include <glm/gtc/matrix_transform.hpp>

#include <algorithm>
#include <cmath>

namespace grphx
{

glm::mat4 infiniteReverseZ(float fovDegrees, float aspect, float nearPlane)
{
    // The Y axis is flipped because Vulkan's clip space points down.
    float const f = 1.0f / std::tan(glm::radians(fovDegrees) * 0.5f);
    glm::mat4 m(0.0f);
    m[0][0] = f / aspect;
    m[1][1] = -f;
    m[2][3] = -1.0f;
    m[3][2] = nearPlane;
    return m;
}

glm::vec3 directionFromAngles(float yawDegrees, float pitchDegrees)
{
    float const yaw = glm::radians(yawDegrees);
    float const pitch = glm::radians(pitchDegrees);
    return {std::sin(yaw) * std::cos(pitch), std::sin(pitch), -std::cos(yaw) * std::cos(pitch)};
}

glm::vec3 FlyCamera::right() const
{
    return glm::normalize(glm::cross(forward(), glm::vec3(0, 1, 0)));
}

CameraView FlyCamera::cameraView() const
{
    return {
        position,
        glm::lookAt(position, position + forward(), glm::vec3(0, 1, 0)),
        fovDegrees,
        0.05f};
}

void FlyCamera::look(float mouseDeltaX, float mouseDeltaY)
{
    yawDegrees += mouseDeltaX * lookSensitivity;
    pitchDegrees = std::clamp(pitchDegrees - mouseDeltaY * lookSensitivity, -89.0f, 89.0f);
}

void FlyCamera::move(bool const *keys, float deltaSeconds)
{
    glm::vec3 direction(0.0f);
    if (keys[SDL_SCANCODE_W])
        direction += forward();
    if (keys[SDL_SCANCODE_S])
        direction -= forward();
    if (keys[SDL_SCANCODE_D])
        direction += right();
    if (keys[SDL_SCANCODE_A])
        direction -= right();
    if (keys[SDL_SCANCODE_E] or keys[SDL_SCANCODE_SPACE])
        direction.y += 1.0f;
    if (keys[SDL_SCANCODE_Q] or keys[SDL_SCANCODE_LCTRL])
        direction.y -= 1.0f;
    if (glm::dot(direction, direction) < 1e-6f)
        return;
    float const speed = moveSpeed * (keys[SDL_SCANCODE_LSHIFT] ? 4.0f : 1.0f);
    position += glm::normalize(direction) * speed * deltaSeconds;
}

} // namespace grphx
