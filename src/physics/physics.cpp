#include "physics/physics.hpp"

#include "core/log.hpp"

#include <Jolt/Core/Factory.h>
#include <Jolt/Physics/Body/BodyCreationSettings.h>
#include <Jolt/Physics/Body/BodyLock.h>
#include <Jolt/Physics/Collision/CastResult.h>
#include <Jolt/Physics/Collision/ObjectLayer.h>
#include <Jolt/Physics/Collision/RayCast.h>
#include <Jolt/RegisterTypes.h>

#include <glm/gtc/matrix_transform.hpp>

#include <algorithm>
#include <cstdarg>
#include <cstdio>
#include <thread>

namespace grphx
{

namespace
{

namespace broad_phase
{
JPH::BroadPhaseLayer const kStatic(0);
JPH::BroadPhaseLayer const kMoving(1);
constexpr unsigned kCount = 2;
} // namespace broad_phase

// Jolt requires a printf-style callback.
void joltTrace(char const *format, ...) // NOLINT(modernize-avoid-variadic-functions)
{
    char buffer[1024];
    va_list args;
    va_start(args, format);
    std::vsnprintf(buffer, sizeof(buffer), format, args);
    va_end(args);
    log::info("[jolt] {}", buffer);
}

#ifdef JPH_ENABLE_ASSERTS
bool joltAssert(char const *expression, char const *message, char const *file, JPH::uint line)
{
    log::error("[jolt] assert {} ({}) at {}:{}", expression, message ? message : "", file, line);
    return true; // break into the debugger
}
#endif

int instances = 0;

} // namespace

// Maps object layers to the two broad-phase trees (static and moving).
class Physics::BroadPhaseLayers final : public JPH::BroadPhaseLayerInterface
{
    public:
        JPH::uint GetNumBroadPhaseLayers() const override { return broad_phase::kCount; }
        JPH::BroadPhaseLayer GetBroadPhaseLayer(JPH::ObjectLayer layer) const override
        {
            return layer == physics_layers::kStatic ? broad_phase::kStatic : broad_phase::kMoving;
        }
#if defined(JPH_EXTERNAL_PROFILE) || defined(JPH_PROFILE_ENABLED)
        char const *GetBroadPhaseLayerName(JPH::BroadPhaseLayer layer) const override
        {
            return layer == broad_phase::kStatic ? "Static" : "Moving";
        }
#endif
};

class Physics::ObjectVsBroadPhaseFilter final : public JPH::ObjectVsBroadPhaseLayerFilter
{
    public:
        bool ShouldCollide(JPH::ObjectLayer layer, JPH::BroadPhaseLayer broadPhase) const override
        {
            // Static objects never need to test against other static objects.
            return layer == physics_layers::kMoving or broadPhase == broad_phase::kMoving;
        }
};

class Physics::ObjectLayerFilter final : public JPH::ObjectLayerPairFilter
{
    public:
        bool ShouldCollide(JPH::ObjectLayer a, JPH::ObjectLayer b) const override
        {
            return a == physics_layers::kMoving or b == physics_layers::kMoving;
        }
};

Physics::Physics()
{
    if (instances++ == 0)
    {
        JPH::RegisterDefaultAllocator();
        JPH::Trace = joltTrace;
        JPH_IF_ENABLE_ASSERTS(JPH::AssertFailed = joltAssert;)
        JPH::Factory::sInstance = new JPH::Factory();
        JPH::RegisterTypes();
    }

    d_broadPhaseLayers = std::make_unique<BroadPhaseLayers>();
    d_objectVsBroadPhaseFilter = std::make_unique<ObjectVsBroadPhaseFilter>();
    d_objectLayerFilter = std::make_unique<ObjectLayerFilter>();
    d_tempAllocator = std::make_unique<JPH::TempAllocatorImpl>(16 * 1024 * 1024);
    int const threads = std::max(1, static_cast<int>(std::thread::hardware_concurrency()) - 2);
    d_jobSystem = std::make_unique<JPH::JobSystemThreadPool>(
        JPH::cMaxPhysicsJobs, JPH::cMaxPhysicsBarriers, threads);

    d_system = std::make_unique<JPH::PhysicsSystem>();
    d_system->Init(
        16384,
        0,
        65536,
        16384,
        *d_broadPhaseLayers,
        *d_objectVsBroadPhaseFilter,
        *d_objectLayerFilter);
    d_system->SetGravity(JPH::Vec3(0.0f, -9.81f, 0.0f));
}

Physics::~Physics()
{
    d_system.reset();
    d_jobSystem.reset();
    d_tempAllocator.reset();
    if (--instances == 0)
    {
        JPH::UnregisterTypes();
        delete JPH::Factory::sInstance;
        JPH::Factory::sInstance = nullptr;
    }
}

void Physics::step(float deltaSeconds)
{
    // Sub-step so fast objects stay stable even when a frame takes long.
    int const collisionSteps = std::clamp(static_cast<int>(std::ceil(deltaSeconds * 60.0f)), 1, 4);
    d_system->Update(deltaSeconds, collisionSteps, d_tempAllocator.get(), d_jobSystem.get());
}

JPH::BodyID Physics::addStatic(JPH::Shape const *shape, glm::vec3 position, glm::quat rotation)
{
    JPH::BodyCreationSettings settings(
        shape,
        JPH::RVec3(toJolt(position)),
        toJolt(rotation),
        JPH::EMotionType::Static,
        physics_layers::kStatic);
    return bodies().CreateAndAddBody(settings, JPH::EActivation::DontActivate);
}

void Physics::removeBodies(std::vector<JPH::BodyID> &bodies)
{
    if (bodies.empty())
        return;
    auto const count = static_cast<int>(bodies.size());
    this->bodies().RemoveBodies(bodies.data(), count);
    this->bodies().DestroyBodies(bodies.data(), count);
    bodies.clear();
}

JPH::BodyID Physics::addDynamic(
    JPH::Shape const *shape, glm::vec3 position, glm::quat rotation, float massKg, float friction)
{
    JPH::BodyCreationSettings settings(
        shape,
        JPH::RVec3(toJolt(position)),
        toJolt(rotation),
        JPH::EMotionType::Dynamic,
        physics_layers::kMoving);
    settings.mFriction = friction;
    settings.mOverrideMassProperties = JPH::EOverrideMassProperties::CalculateInertia;
    settings.mMassPropertiesOverride.mMass = massKg;
    return bodies().CreateAndAddBody(settings, JPH::EActivation::Activate);
}

glm::mat4 Physics::bodyTransform(JPH::BodyID body) const
{
    JPH::RVec3 position;
    JPH::Quat rotation;
    d_system->GetBodyInterface().GetPositionAndRotation(body, position, rotation);
    return glm::translate(glm::mat4(1.0f), toGlm(JPH::Vec3(position))) *
        glm::mat4_cast(toGlm(rotation));
}

float Physics::raycast(glm::vec3 from, glm::vec3 to) const
{
    JPH::RRayCast const ray(JPH::RVec3(toJolt(from)), toJolt(to - from));
    JPH::RayCastResult hit;
    if (d_system->GetNarrowPhaseQuery().CastRay(ray, hit))
        return hit.mFraction;
    return 1.0f;
}

std::optional<RayHit> Physics::raycastStatic(glm::vec3 from, glm::vec3 to) const
{
    JPH::RRayCast const ray(JPH::RVec3(toJolt(from)), toJolt(to - from));
    JPH::RayCastResult hit;
    JPH::SpecifiedObjectLayerFilter const staticOnly(physics_layers::kStatic);
    if (not d_system->GetNarrowPhaseQuery().CastRay(ray, hit, {}, staticOnly))
        return std::nullopt;
    JPH::RVec3 const point = ray.GetPointOnRay(hit.mFraction);
    JPH::BodyLockRead const lock(d_system->GetBodyLockInterface(), hit.mBodyID);
    if (not lock.Succeeded())
        return std::nullopt;
    JPH::Vec3 const normal = lock.GetBody().GetWorldSpaceSurfaceNormal(hit.mSubShapeID2, point);
    return RayHit{toGlm(JPH::Vec3(point)), toGlm(normal)};
}

} // namespace grphx
