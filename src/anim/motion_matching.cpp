#include "anim/motion_matching.hpp"

#include "anim/body_colliders.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

namespace grphx
{

namespace
{

constexpr size_t kSamples = 32;          // frames taken from each gait cycle
constexpr float kSearchInterval = 0.10f; // seconds between searches
constexpr float kSwitchHalfLife = 0.08f; // seconds: how fast a switch between frames settles
constexpr float kKeepBonus = 0.15f;      // cost added to frames of another clip: no dithering
constexpr float kFeetWeight = 1.0f;
constexpr float kFeetSpeedWeight = 0.4f;
constexpr float kPathWeight = 1.6f;

} // namespace

MotionMatching::Feet MotionMatching::feet(SkinnedModel const &model, Pose const &pose)
{
    computeNodeTransforms(model, pose, d_transforms);
    return {glm::vec3(d_transforms[d_ankles[0]][3]), glm::vec3(d_transforms[d_ankles[1]][3])};
}

MotionMatching::Features MotionMatching::features(
    Feet const &feet, Feet const &velocity, glm::vec2 now, glm::vec2 soon, glm::vec2 later)
{
    return {
        feet[0].x,
        feet[0].y,
        feet[0].z,
        feet[1].x,
        feet[1].y,
        feet[1].z,
        velocity[0].x,
        velocity[0].y,
        velocity[0].z,
        velocity[1].x,
        velocity[1].y,
        velocity[1].z,
        now.x,
        now.y,
        soon.x,
        soon.y,
        later.x,
        later.y};
}

MotionMatching::MotionMatching(SkinnedModel const &model)
{
    auto const left = model.humanBones.find("leftFoot");
    auto const right = model.humanBones.find("rightFoot");
    if (left == model.humanBones.end() or right == model.humanBones.end())
        return;
    d_ankles = {static_cast<size_t>(left->second), static_cast<size_t>(right->second)};
    float const scale = maxScale(model.rootFix);
    // Each gait travels one way: x to the character's left, y forward. Standing travels not at
    // all, so the matcher can also come to a stop.
    for (auto const &[name, direction] :
         {std::pair{"Idle", glm::vec2(0, 0)},
          {"Walking", glm::vec2(0, 1)},
          {"Jogging", glm::vec2(0, 1)},
          {"Running", glm::vec2(0, 1)},
          {"Backward", glm::vec2(0, -1)},
          {"StrafeLeft", glm::vec2(1, 0)},
          {"StrafeRight", glm::vec2(-1, 0)}})
    {
        int const idx = model.findClip(name);
        if (idx < 0)
            continue;
        AnimationClip const &clip = model.clips[static_cast<size_t>(idx)];
        if (clip.duration <= 0.0f)
            continue;
        glm::vec2 const travel = direction * clip.speed * scale;
        float const step = clip.duration / kSamples;
        Pose pose = model.restPose;
        sampleClip(clip, clip.duration - step, pose);
        Feet last = feet(model, pose);
        for (size_t sample = 0; sample < kSamples; ++sample)
        {
            float const time = static_cast<float>(sample) * step;
            sampleClip(clip, time, pose);
            Feet const now = feet(model, pose);
            Feet const velocity{(now[0] - last[0]) / step, (now[1] - last[1]) / step};
            // A gait cycle keeps its speed: its path is the same now and later.
            d_frames.push_back(
                {idx, time, travel, features(now, velocity, travel, travel, travel)});
            last = now;
        }
    }
    normalize();
}

void MotionMatching::normalize()
{
    if (d_frames.empty())
        return;
    // Groups share one spread, so a group's axes keep their proportions (a foot's height and
    // its forward position stay comparable).
    constexpr std::array<std::pair<size_t, size_t>, 3> kGroups{{{0, 6}, {6, 12}, {12, 18}}};
    constexpr std::array<float, 3> kWeights{kFeetWeight, kFeetSpeedWeight, kPathWeight};
    for (size_t group = 0; group != kGroups.size(); ++group)
    {
        auto const [first, last] = kGroups[group];
        double sum = 0.0;
        double squares = 0.0;
        size_t count = 0;
        for (Frame const &frame : d_frames)
            for (size_t feature = first; feature != last; ++feature)
            {
                sum += frame.features[feature];
                squares += static_cast<double>(frame.features[feature]) * frame.features[feature];
                ++count;
            }
        double const mean = sum / static_cast<double>(count);
        double const variance = squares / static_cast<double>(count) - mean * mean;
        float const spread =
            std::max(static_cast<float>(std::sqrt(std::max(variance, 0.0))), 1e-3f);
        for (size_t feature = first; feature != last; ++feature)
            d_scale[feature] = std::sqrt(kWeights[group]) / spread;
    }
}

void MotionMatching::update(
    Pose &gait,
    SkinnedModel const &model,
    Pose const &previous,
    glm::vec2 travel,
    glm::vec2 intent,
    float dt,
    bool active,
    bool inertialized)
{
    if (d_frames.empty() or previous.empty() or dt <= 0.0f)
        return;
    Feet const now = feet(model, previous);
    Feet const velocity = d_history
        ? Feet{(now[0] - d_previousFeet[0]) / dt, (now[1] - d_previousFeet[1]) / dt}
        : Feet{};
    d_previousFeet = now;
    d_history = true;
    if (not active)
    {
        d_clip = -1;
        d_searchTime = 0.0f;
        d_inertializer.reset();
        d_crossfade = 1.0f;
        return;
    }
    d_searchTime -= dt;
    if (d_searchTime <= 0.0f)
    {
        d_searchTime = kSearchInterval;
        // The path: from how the character moves now towards what the player asks for.
        Features const query = features(
            now, velocity, travel, glm::mix(travel, intent, 0.5f), glm::mix(travel, intent, 0.85f));
        float best = std::numeric_limits<float>::max();
        Frame const *choice = nullptr;
        for (Frame const &frame : d_frames)
        {
            float cost = frame.clip != d_clip ? kKeepBonus : 0.0f;
            for (size_t feature = 0; feature != kFeatures and cost < best; ++feature)
            {
                float const difference =
                    (query[feature] - frame.features[feature]) * d_scale[feature];
                cost += difference * difference;
            }
            if (cost < best)
            {
                best = cost;
                choice = &frame;
            }
        }
        // A jump within the playing clip is not worth a transition; another clip is.
        if (choice and choice->clip != d_clip)
        {
            if (inertialized and d_clip >= 0)
                d_inertializer.transition(kSwitchHalfLife);
            if (not inertialized)
            {
                d_outgoing = previous;
                d_crossfade = 0.0f;
            }
            d_clip = choice->clip;
            d_time = choice->time;
            d_clipSpeed = glm::length(choice->travel);
        }
    }
    if (d_clip < 0)
        return;
    AnimationClip const &clip = model.clips[static_cast<size_t>(d_clip)];
    gait = model.restPose;
    sampleClip(clip, d_time, gait);
    if (inertialized)
    {
        d_crossfade = 1.0f;
        d_inertializer.apply(gait, dt);
    }
    else
    {
        d_inertializer.reset();
        constexpr float kCrossfadeSeconds = 0.13f;
        d_crossfade = std::min(1.0f, d_crossfade + dt / kCrossfadeSeconds);
        if (d_crossfade < 1.0f)
            blendPoses(d_outgoing, gait, glm::smoothstep(0.0f, 1.0f, d_crossfade), gait);
    }
    // Play the gait as fast as the character moves, within what still reads as that gait.
    float const rate =
        d_clipSpeed > 0.1f ? std::clamp(glm::length(travel) / d_clipSpeed, 0.5f, 2.0f) : 1.0f;
    d_time = std::fmod(d_time + dt * rate, clip.duration);
}

} // namespace grphx
