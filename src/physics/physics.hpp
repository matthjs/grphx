#pragma once

// Jolt must be included first: it sets up its configuration macros.
#include <Jolt/Jolt.h>

#include <Jolt/Core/JobSystemThreadPool.h>
#include <Jolt/Core/TempAllocator.h>
#include <Jolt/Physics/Body/BodyInterface.h>
#include <Jolt/Physics/Collision/BroadPhase/BroadPhaseLayer.h>
#include <Jolt/Physics/Collision/Shape/Shape.h>
#include <Jolt/Physics/PhysicsSystem.h>

#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>

#include <memory>
#include <optional>

namespace grphx
{

namespace physics_layers
{
constexpr JPH::ObjectLayer kStatic = 0; // terrain, rocks, trees, ruins
constexpr JPH::ObjectLayer kMoving = 1; // crates, balls, the player
constexpr JPH::ObjectLayer kCount = 2;
} // namespace physics_layers

inline JPH::Vec3 toJolt(glm::vec3 v)
{
    return {v.x, v.y, v.z};
}
inline glm::vec3 toGlm(JPH::Vec3Arg v)
{
    return {v.GetX(), v.GetY(), v.GetZ()};
}
inline glm::quat toGlm(JPH::QuatArg q)
{
    return {q.GetW(), q.GetX(), q.GetY(), q.GetZ()};
}
inline JPH::Quat toJolt(glm::quat q)
{
    return {q.x, q.y, q.z, q.w};
}

// Where a ray hit the static world.
struct RayHit
{
    glm::vec3 point{0.0f};
    glm::vec3 normal{0.0f}; // of the surface, unit length
};

// Owns the Jolt physics world.
class Physics
{
    class BroadPhaseLayers;
    class ObjectVsBroadPhaseFilter;
    class ObjectLayerFilter;

    std::unique_ptr<BroadPhaseLayers>         d_broadPhaseLayers;
    std::unique_ptr<ObjectVsBroadPhaseFilter> d_objectVsBroadPhaseFilter;
    std::unique_ptr<ObjectLayerFilter>        d_objectLayerFilter;
    std::unique_ptr<JPH::TempAllocatorImpl>   d_tempAllocator;
    std::unique_ptr<JPH::JobSystemThreadPool> d_jobSystem;
    std::unique_ptr<JPH::PhysicsSystem>       d_system;

    public:
        Physics();
        ~Physics();
        Physics(Physics const &) = delete;
        Physics &operator=(Physics const &) = delete;

        void step(float deltaSeconds);

        JPH::BodyID addStatic(
            JPH::Shape const *shape,
            glm::vec3 position,
            glm::quat rotation = glm::quat(1, 0, 0, 0));
        JPH::BodyID addDynamic(
            JPH::Shape const *shape,
            glm::vec3 position,
            glm::quat rotation,
            float massKg,
            float friction = 0.6f);
        // Takes bodies out of the world and destroys them.
        void removeBodies(std::vector<JPH::BodyID> &bodies);
        glm::mat4 bodyTransform(JPH::BodyID body) const;

        // Fraction (0..1) along from->to of the first hit, or 1 if nothing was hit.
        float raycast(glm::vec3 from, glm::vec3 to) const;
        // The first static surface (terrain, rocks, walls) between from and to, if any.
        std::optional<RayHit> raycastStatic(glm::vec3 from, glm::vec3 to) const;

        JPH::PhysicsSystem &system() { return *d_system; }
        JPH::BodyInterface &bodies() { return d_system->GetBodyInterface(); }
        JPH::TempAllocator &tempAllocator() { return *d_tempAllocator; }
};

} // namespace grphx
