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

namespace grphx {

namespace PhysicsLayers {
constexpr JPH::ObjectLayer kStatic = 0; // terrain, rocks, trees, ruins
constexpr JPH::ObjectLayer kMoving = 1; // crates, balls, the player
constexpr JPH::ObjectLayer kCount = 2;
} // namespace PhysicsLayers

inline JPH::Vec3 toJolt(glm::vec3 v) { return {v.x, v.y, v.z}; }
inline glm::vec3 toGlm(JPH::Vec3Arg v) { return {v.GetX(), v.GetY(), v.GetZ()}; }
inline glm::quat toGlm(JPH::QuatArg q) { return {q.GetW(), q.GetX(), q.GetY(), q.GetZ()}; }
inline JPH::Quat toJolt(glm::quat q) { return {q.x, q.y, q.z, q.w}; }

// Owns the Jolt physics world.
class Physics {
public:
    Physics();
    ~Physics();
    Physics(const Physics&) = delete;
    Physics& operator=(const Physics&) = delete;

    void step(float deltaSeconds);

    JPH::BodyID addStatic(const JPH::Shape* shape, glm::vec3 position, glm::quat rotation = glm::quat(1, 0, 0, 0));
    JPH::BodyID addDynamic(const JPH::Shape* shape, glm::vec3 position, glm::quat rotation, float massKg,
                           float friction = 0.6f);
    glm::mat4 bodyTransform(JPH::BodyID body) const;

    // Fraction (0..1) along from->to of the first hit, or 1 if nothing was hit.
    float raycast(glm::vec3 from, glm::vec3 to) const;

    JPH::PhysicsSystem& system() { return *system_; }
    JPH::BodyInterface& bodies() { return system_->GetBodyInterface(); }
    JPH::TempAllocator& tempAllocator() { return *tempAllocator_; }

private:
    class BroadPhaseLayers;
    class ObjectVsBroadPhaseFilter;
    class ObjectLayerFilter;

    std::unique_ptr<BroadPhaseLayers> broadPhaseLayers_;
    std::unique_ptr<ObjectVsBroadPhaseFilter> objectVsBroadPhaseFilter_;
    std::unique_ptr<ObjectLayerFilter> objectLayerFilter_;
    std::unique_ptr<JPH::TempAllocatorImpl> tempAllocator_;
    std::unique_ptr<JPH::JobSystemThreadPool> jobSystem_;
    std::unique_ptr<JPH::PhysicsSystem> system_;
};

} // namespace grphx
