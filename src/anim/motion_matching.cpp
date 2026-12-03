#include "anim/motion_matching.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

namespace grphx
{

MotionMatching::Feet MotionMatching::feet(SkinnedModel const &model, Pose const &pose)
{
    computeNodeTransforms(model, pose, d_transforms);
    return {glm::vec3(d_transforms[d_ankles[0]][3]), glm::vec3(d_transforms[d_ankles[1]][3])};
}

MotionMatching::MotionMatching(SkinnedModel const &model)
{
    if (model.findClip("StrafeLeft") < 0)
        return;
    d_ankles = {
        static_cast<size_t>(model.humanBones.at("leftFoot")),
        static_cast<size_t>(model.humanBones.at("rightFoot"))};
    for (auto const &[name, travel] :
         {std::pair{"Walking", glm::vec2(0, 0.25f)},
          {"Running", glm::vec2(0, 1)},
          {"Backward", glm::vec2(0, -0.75f)},
          {"StrafeLeft", glm::vec2(1, 0)},
          {"StrafeRight", glm::vec2(-1, 0)}})
    {
        int const idx = model.findClip(name);
        if (idx < 0)
            continue;
        AnimationClip const &clip = model.clips[static_cast<size_t>(idx)];
        constexpr size_t kSamples = 32;
        float const step = clip.duration / kSamples;
        Pose pose = model.restPose;
        sampleClip(clip, clip.duration - step, pose);
        Feet last = feet(model, pose);
        for (size_t sample = 0; sample < kSamples; ++sample)
        {
            float const time = static_cast<float>(sample) * step;
            sampleClip(clip, time, pose);
            Feet const now = feet(model, pose);
            d_frames.push_back(
                {idx, time, travel, now, {(now[0] - last[0]) / step, (now[1] - last[1]) / step}});
            last = now;
        }
    }
}

void MotionMatching::update(
    Pose &gait,
    SkinnedModel const &model,
    Pose const &previous,
    glm::vec2 travel,
    glm::vec2 intent,
    float dt,
    bool active)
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
        return;
    }
    d_searchTime -= dt;
    if (d_searchTime <= 0.0f)
    {
        d_searchTime = 0.10f;
        float best = std::numeric_limits<float>::max();
        Frame const *choice = nullptr;
        for (Frame const &frame : d_frames)
        {
            glm::vec2 const near = travel - frame.travel;
            glm::vec2 const far = intent - frame.travel;
            float cost = glm::dot(near, near) + 0.4f * glm::dot(far, far);
            for (size_t foot = 0; foot < now.size(); ++foot)
            {
                glm::vec3 const offset = now[foot] - frame.feet[foot];
                glm::vec3 const speed = velocity[foot] - frame.velocity[foot];
                cost += 0.65f * glm::dot(offset, offset) + 0.007f * glm::dot(speed, speed);
            }
            if (frame.clip != d_clip)
                cost += 0.12f;
            if (cost < best)
            {
                best = cost;
                choice = &frame;
            }
        }
        if (choice and choice->clip != d_clip)
        {
            d_outgoing = previous;
            d_clip = choice->clip;
            d_time = choice->time;
            d_transition = 0.0f;
        }
    }
    if (d_clip < 0)
        return;
    AnimationClip const &clip = model.clips[static_cast<size_t>(d_clip)];
    gait = model.restPose;
    sampleClip(clip, d_time, gait);
    d_transition = std::min(1.0f, d_transition + dt / 0.13f);
    if (d_transition < 1.0f)
        blendPoses(d_outgoing, gait, glm::smoothstep(0.0f, 1.0f, d_transition), gait);
    float const rate = std::clamp(0.75f + 0.48f * glm::length(travel), 0.75f, 1.55f);
    d_time = std::fmod(d_time + dt * rate, clip.duration);
}

} // namespace grphx
