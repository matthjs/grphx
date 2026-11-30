#include "physics/physics.hpp"

#include "core/log.hpp"

#include <Jolt/Core/Factory.h>
#include <Jolt/Physics/Body/BodyCreationSettings.h>
#include <Jolt/Physics/Collision/CastResult.h>
#include <Jolt/Physics/Collision/RayCast.h>
#include <Jolt/RegisterTypes.h>

#include <glm/gtc/matrix_transform.hpp>

#include <algorithm>
#include <cstdarg>
#include <cstdio>
#include <thread>

namespace grphx {

namespace {

namespace BroadPhase {
const JPH::BroadPhaseLayer kStatic(0);
const JPH::BroadPhaseLayer kMoving(1);
constexpr unsigned kCount = 2;
} // namespace BroadPhase

void joltTrace(const char* format, ...) {
    char buffer[1024];
    va_list args;
    va_start(args, format);
    std::vsnprintf(buffer, sizeof(buffer), format, args);
    va_end(args);
    log::info("[jolt] {}", buffer);
}

#ifdef JPH_ENABLE_ASSERTS
bool joltAssert(const char* expression, const char* message, const char* file, JPH::uint line) {
    log::error("[jolt] assert {} ({}) at {}:{}", expression, message ? message : "", file, line);
    return true; // break into the debugger
}
#endif

int instances = 0;

} // namespace

// Maps object layers to the two broad-phase trees (static and moving).
class Physics::BroadPhaseLayers final : public JPH::BroadPhaseLayerInterface {
public:
    JPH::uint GetNumBroadPhaseLayers() const override { return BroadPhase::kCount; }
    JPH::BroadPhaseLayer GetBroadPhaseLayer(JPH::ObjectLayer layer) const override {
        return layer == PhysicsLayers::kStatic ? BroadPhase::kStatic : BroadPhase::kMoving;
    }
#if defined(JPH_EXTERNAL_PROFILE) || defined(JPH_PROFILE_ENABLED)
    const char* GetBroadPhaseLayerName(JPH::BroadPhaseLayer layer) const override {
        return layer == BroadPhase::kStatic ? "Static" : "Moving";
    }
#endif
};

class Physics::ObjectVsBroadPhaseFilter final : public JPH::ObjectVsBroadPhaseLayerFilter {
public:
    bool ShouldCollide(JPH::ObjectLayer layer, JPH::BroadPhaseLayer broadPhase) const override {
        // Static objects never need to test against other static objects.
        return layer == PhysicsLayers::kMoving || broadPhase == BroadPhase::kMoving;
    }
};

class Physics::ObjectLayerFilter final : public JPH::ObjectLayerPairFilter {
public:
    bool ShouldCollide(JPH::ObjectLayer a, JPH::ObjectLayer b) const override {
        return a == PhysicsLayers::kMoving || b == PhysicsLayers::kMoving;
    }
};

Physics::Physics() {
    if (instances++ == 0) {
        JPH::RegisterDefaultAllocator();
        JPH::Trace = joltTrace;
        JPH_IF_ENABLE_ASSERTS(JPH::AssertFailed = joltAssert;)
        JPH::Factory::sInstance = new JPH::Factory();
        JPH::RegisterTypes();
    }

    broadPhaseLayers_ = std::make_unique<BroadPhaseLayers>();
    objectVsBroadPhaseFilter_ = std::make_unique<ObjectVsBroadPhaseFilter>();
    objectLayerFilter_ = std::make_unique<ObjectLayerFilter>();
    tempAllocator_ = std::make_unique<JPH::TempAllocatorImpl>(16 * 1024 * 1024);
    const int threads = std::max(1, static_cast<int>(std::thread::hardware_concurrency()) - 2);
    jobSystem_ = std::make_unique<JPH::JobSystemThreadPool>(JPH::cMaxPhysicsJobs, JPH::cMaxPhysicsBarriers, threads);

    system_ = std::make_unique<JPH::PhysicsSystem>();
    system_->Init(16384, 0, 65536, 16384, *broadPhaseLayers_, *objectVsBroadPhaseFilter_, *objectLayerFilter_);
    system_->SetGravity(JPH::Vec3(0.0f, -9.81f, 0.0f));
}

Physics::~Physics() {
    system_.reset();
    jobSystem_.reset();
    tempAllocator_.reset();
    if (--instances == 0) {
        JPH::UnregisterTypes();
        delete JPH::Factory::sInstance;
        JPH::Factory::sInstance = nullptr;
    }
}

void Physics::step(float deltaSeconds) {
    // Sub-step so fast objects stay stable even when a frame takes long.
    const int collisionSteps = std::clamp(static_cast<int>(std::ceil(deltaSeconds * 60.0f)), 1, 4);
    system_->Update(deltaSeconds, collisionSteps, tempAllocator_.get(), jobSystem_.get());
}

JPH::BodyID Physics::addStatic(const JPH::Shape* shape, glm::vec3 position, glm::quat rotation) {
    JPH::BodyCreationSettings settings(shape, JPH::RVec3(toJolt(position)), toJolt(rotation),
                                       JPH::EMotionType::Static, PhysicsLayers::kStatic);
    return bodies().CreateAndAddBody(settings, JPH::EActivation::DontActivate);
}

JPH::BodyID Physics::addDynamic(const JPH::Shape* shape, glm::vec3 position, glm::quat rotation, float massKg,
                                float friction) {
    JPH::BodyCreationSettings settings(shape, JPH::RVec3(toJolt(position)), toJolt(rotation),
                                       JPH::EMotionType::Dynamic, PhysicsLayers::kMoving);
    settings.mFriction = friction;
    settings.mOverrideMassProperties = JPH::EOverrideMassProperties::CalculateInertia;
    settings.mMassPropertiesOverride.mMass = massKg;
    return bodies().CreateAndAddBody(settings, JPH::EActivation::Activate);
}

glm::mat4 Physics::bodyTransform(JPH::BodyID body) const {
    JPH::RVec3 position;
    JPH::Quat rotation;
    system_->GetBodyInterface().GetPositionAndRotation(body, position, rotation);
    return glm::translate(glm::mat4(1.0f), toGlm(JPH::Vec3(position))) * glm::mat4_cast(toGlm(rotation));
}

float Physics::raycast(glm::vec3 from, glm::vec3 to) const {
    const JPH::RRayCast ray(JPH::RVec3(toJolt(from)), toJolt(to - from));
    JPH::RayCastResult hit;
    if (system_->GetNarrowPhaseQuery().CastRay(ray, hit))
        return hit.mFraction;
    return 1.0f;
}

} // namespace grphx
