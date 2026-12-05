#include "anim/motion_check.hpp"

#include "anim/emote_fit.hpp"
#include "anim/mannequin.hpp"
#include "core/log.hpp"

#include <glm/gtc/quaternion.hpp>
#include <glm/gtx/norm.hpp>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <format>
#include <limits>
#include <map>
#include <optional>
#include <string_view>
#include <utility>

namespace grphx
{

namespace
{

constexpr float kSampleRate = 60.0f; // samples per second
constexpr size_t kLeft = 0;
constexpr size_t kRight = 1;
constexpr std::array<char const *, 2> kSideNames{"left", "right"};

// Joint positions of one moment, in metres, with the character's facing.
struct Sample
{
    float                    time = 0.0f;
    glm::vec3                hips{0.0f};
    glm::vec3                chest{0.0f};
    glm::vec3                head{0.0f};
    std::array<glm::vec3, 2> shoulder{};
    std::array<glm::vec3, 2> elbow{};
    std::array<glm::vec3, 2> wrist{};
    std::array<glm::vec3, 2> hip{};
    std::array<glm::vec3, 2> knee{};
    std::array<glm::vec3, 2> ankle{};
    glm::vec3                forward{0.0f, 0.0f, 1.0f}; // horizontal, from the hips
    std::vector<glm::quat>   rotations;                 // model space, per node
    std::vector<glm::vec3>   joints;                    // metres, per node
};

// A stretch of consecutive moments where a check fails.
struct Episode
{
    float start = 0.0f;
    float end = 0.0f;
    float worst = 0.0f;
    float worstTime = 0.0f;
    float total = 0.0f; // the values summed over time (for slides: the distance)
};

std::vector<Episode> episodes(
    std::vector<Sample> const &samples, std::vector<std::optional<float>> const &values, float dt)
{
    std::vector<Episode> result;
    bool open = false;
    for (size_t idx = 0; idx != values.size(); ++idx)
    {
        std::optional<float> const value = values[idx];
        if (not value)
        {
            open = false;
            continue;
        }
        float const time = samples[idx].time;
        if (not open)
            result.push_back({time, time, *value, time, 0.0f});
        open = true;
        Episode &episode = result.back();
        episode.end = time;
        episode.total += *value * dt;
        if (*value > episode.worst)
        {
            episode.worst = *value;
            episode.worstTime = time;
        }
    }
    return result;
}

std::string when(Episode const &episode)
{
    if (episode.end - episode.start < 0.02f)
        return std::format("at {:.2f} s", episode.start);
    return std::format("{:.2f}-{:.2f} s", episode.start, episode.end);
}

// Adds one problem per episode, at most three, then a count of the rest.
void report(
    std::vector<std::string> &out,
    std::vector<Episode> const &found,
    auto const &describe,
    float minimumLength = 0.0f)
{
    size_t shown = 0;
    size_t hidden = 0;
    for (Episode const &episode : found)
    {
        if (episode.end - episode.start < minimumLength)
            continue;
        if (shown == 3)
        {
            ++hidden;
            continue;
        }
        out.push_back(describe(episode));
        ++shown;
    }
    if (hidden > 0)
        out.back() += std::format(" (and {} more times like that)", hidden);
}

// "rightLowerArm" -> "right lower arm".
std::string boneName(std::string const &name)
{
    std::string result;
    for (char const ch : name)
    {
        if (std::isupper(static_cast<unsigned char>(ch)))
            result += ' ';
        result += static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return result;
}

float distanceToSegment(glm::vec3 const &point, glm::vec3 const &from, glm::vec3 const &to)
{
    glm::vec3 const along = to - from;
    float const t = std::clamp(
        glm::dot(point - from, along) / std::max(glm::length2(along), 1e-8f), 0.0f, 1.0f);
    return glm::distance(point, from + along * t);
}

// Closest distance between two segments, by sampling one of them finely (accurate enough here).
float segmentDistance(
    glm::vec3 const &a0, glm::vec3 const &a1, glm::vec3 const &b0, glm::vec3 const &b1)
{
    float closest = std::numeric_limits<float>::max();
    for (size_t step = 0; step <= 16; ++step)
        closest = std::min(
            closest, distanceToSegment(glm::mix(a0, a1, static_cast<float>(step) / 16.0f), b0, b1));
    return closest;
}

float angleDegrees(glm::vec3 const &a, glm::vec3 const &b)
{
    float const cosine = glm::dot(a, b) / std::max(glm::length(a) * glm::length(b), 1e-8f);
    return glm::degrees(std::acos(std::clamp(cosine, -1.0f, 1.0f)));
}

float rotationDegrees(glm::quat const &from, glm::quat const &to)
{
    float const w = std::abs(glm::dot(from, to));
    return glm::degrees(2.0f * std::acos(std::min(w, 1.0f)));
}

// Convex hull of points on the ground (x, z), counter-clockwise.
std::vector<glm::vec2> convexHull(std::vector<glm::vec2> points)
{
    std::ranges::sort(
        points, [](glm::vec2 a, glm::vec2 b) { return a.x < b.x or (a.x == b.x and a.y < b.y); });
    if (points.size() < 3)
        return points;
    auto const cross = [](glm::vec2 o, glm::vec2 a, glm::vec2 b)
    { return (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x); };
    std::vector<glm::vec2> hull(2 * points.size());
    size_t size = 0;
    for (glm::vec2 const point : points) // lower half
    {
        while (size >= 2 and cross(hull[size - 2], hull[size - 1], point) <= 0.0f)
            --size;
        hull[size++] = point;
    }
    size_t const lower = size + 1;
    for (size_t idx = points.size() - 1; idx-- > 0;) // upper half
    {
        while (size >= lower and cross(hull[size - 2], hull[size - 1], points[idx]) <= 0.0f)
            --size;
        hull[size++] = points[idx];
    }
    hull.resize(size - 1);
    return hull;
}

// How far `point` lies outside the convex polygon (0 inside), and the nearest point on it.
std::pair<float, glm::vec2> outside(std::vector<glm::vec2> const &hull, glm::vec2 point)
{
    if (hull.empty())
        return {0.0f, point};
    bool inside = hull.size() >= 3;
    float closest = std::numeric_limits<float>::max();
    glm::vec2 nearest = hull[0];
    for (size_t idx = 0; idx != hull.size(); ++idx)
    {
        glm::vec2 const a = hull[idx];
        glm::vec2 const b = hull[(idx + 1) % hull.size()];
        glm::vec2 const edge = b - a;
        if (edge.x * (point.y - a.y) - edge.y * (point.x - a.x) < 0.0f)
            inside = false;
        float const t = std::clamp(
            glm::dot(point - a, edge) / std::max(glm::dot(edge, edge), 1e-8f), 0.0f, 1.0f);
        glm::vec2 const onEdge = a + edge * t;
        if (float const distance = glm::distance(point, onEdge); distance < closest)
        {
            closest = distance;
            nearest = onEdge;
        }
    }
    return {inside ? 0.0f : closest, nearest};
}

// Joint positions over the clip, sampled evenly, the last sample at its end.
std::vector<Sample>
sampleJoints(SkinnedModel const &model, AnimationClip const &clip, bool glides, float &dt)
{
    auto const bone = [&](char const *name)
    { return static_cast<size_t>(model.humanBones.at(name)); };
    size_t const count =
        std::max<size_t>(1, static_cast<size_t>(std::ceil(clip.duration * kSampleRate)));
    dt = clip.duration / static_cast<float>(count);
    float const scale = glm::length(glm::vec3(model.rootFix[0]));
    float const glideSpeed = glides ? clip.speed * scale : 0.0f;

    std::vector<Sample> samples;
    std::vector<glm::mat4> transforms;
    for (size_t idx = 0; idx <= count; ++idx)
    {
        Sample sample{.time = dt * static_cast<float>(idx)};
        Pose pose = model.restPose;
        sampleClip(clip, sample.time, pose);
        computeNodeTransforms(model, pose, transforms);
        // A gliding emote carries the body backwards (-z), so planted feet stay put in the world.
        glm::vec3 const travel(0.0f, 0.0f, -glideSpeed * sample.time);
        auto const at = [&](char const *name)
        { return glm::vec3(model.rootFix * transforms[bone(name)][3]) + travel; };
        sample.hips = at("hips");
        sample.chest = at("spine");
        sample.head = at("head");
        for (size_t side = 0; side != 2; ++side)
        {
            std::string const prefix = kSideNames[side];
            sample.shoulder[side] = at((prefix + "UpperArm").c_str());
            sample.elbow[side] = at((prefix + "LowerArm").c_str());
            sample.wrist[side] = at((prefix + "Hand").c_str());
            sample.hip[side] = at((prefix + "UpperLeg").c_str());
            sample.knee[side] = at((prefix + "LowerLeg").c_str());
            sample.ankle[side] = at((prefix + "Foot").c_str());
        }
        // The front, square to the line from the right hip to the left: it stays level when the
        // pelvis tips past upright, as on all fours, where the hips' own front points down.
        glm::vec3 const left = sample.hip[0] - sample.hip[1];
        glm::vec3 const facing(-left.z, 0.0f, left.x);
        if (glm::length(glm::vec2(facing.x, facing.z)) > 1e-3f)
            sample.forward = glm::normalize(glm::vec3(facing.x, 0.0f, facing.z));
        for (glm::mat4 const &transform : transforms)
        {
            sample.rotations.push_back(glm::normalize(glm::quat_cast(glm::mat3(transform))));
            sample.joints.emplace_back(glm::vec3(model.rootFix * transform[3]) + travel);
        }
        samples.push_back(std::move(sample));
    }
    return samples;
}

// The standing pose's ankle and hips heights: what the checks measure against.
std::pair<float, float> standingHeights(SkinnedModel const &model)
{
    Pose pose = model.restPose;
    if (int const idle = model.findClip("Idle"); idle >= 0)
        sampleClip(model.clips[static_cast<size_t>(idle)], 0.0f, pose);
    std::vector<glm::mat4> transforms;
    computeNodeTransforms(model, pose, transforms);
    auto const height = [&](char const *name)
    {
        auto const node = static_cast<size_t>(model.humanBones.at(name));
        return (model.rootFix * transforms[node][3]).y;
    };
    return {std::min(height("leftFoot"), height("rightFoot")), height("hips")};
}

std::string_view direction(glm::vec2 offset, glm::vec3 const &forward)
{
    glm::vec2 const ahead(forward.x, forward.z);
    glm::vec2 const right(-forward.z, forward.x);
    float const along = glm::dot(offset, ahead);
    float const across = glm::dot(offset, right);
    if (std::abs(along) >= std::abs(across))
        return along > 0.0f ? "forwards" : "backwards";
    return across > 0.0f ? "to the right" : "to the left";
}

// A wrist this far from a body part's surface touches it (the hand is between them).
constexpr float kHandReach = 0.05f;
constexpr float kHandsTogether = 0.12f; // wrists this close: the hands touch
constexpr float kHandOnGround = 0.07f;  // a wrist this high: the hand is on the ground
constexpr float kShortestTouch = 0.3f;  // seconds; shorter touches pass by
constexpr float kTouchGap = 0.1f;       // seconds of a touch let go that still count as one

// What a hand touches at one moment: the nearest of the body's parts and the other hand, if any.
std::string
touchedBy(SkinnedModel const &mannequin, BodyShape const &body, Sample const &sample, size_t side)
{
    glm::vec3 const wrist = sample.wrist[side];
    std::string nearest;
    float closest = glm::distance(wrist, sample.wrist[1 - side]) - kHandsTogether;
    if (closest < 0.0f)
        nearest = "otherHand";
    if (float const gap = wrist.y - kHandOnGround; gap < closest)
    {
        closest = gap;
        nearest = "ground";
    }
    std::string const otherArm = kSideNames[1 - side];
    for (std::string_view const part : kContactTargets)
    {
        // A hand can't touch its own arm.
        if (part.ends_with("Arm") and not part.starts_with(otherArm))
            continue;
        std::optional<PartFrame> const frame = body.frame(mannequin, sample.joints, part);
        if (not frame)
            continue;
        if (float const gap = body.clearance(*frame, part, wrist) - kHandReach; gap < closest)
        {
            closest = gap;
            nearest = part;
        }
    }
    return closest < 0.0f ? nearest : std::string();
}

// Spans where `touched` names the same thing, small gaps bridged, as contacts of `limb`.
void addSpans(
    std::vector<EmoteContact> &out,
    std::string const &limb,
    std::vector<std::string> touched,
    float dt,
    float duration)
{
    auto const gap = static_cast<size_t>(kTouchGap / dt);
    for (size_t idx = 1; idx < touched.size(); ++idx)
        if (touched[idx].empty() and not touched[idx - 1].empty())
            for (size_t ahead = idx + 1; ahead < std::min(touched.size(), idx + gap + 1); ++ahead)
                if (touched[ahead] == touched[idx - 1])
                {
                    std::fill(
                        touched.begin() + static_cast<std::ptrdiff_t>(idx),
                        touched.begin() + static_cast<std::ptrdiff_t>(ahead),
                        touched[idx - 1]);
                    break;
                }
    auto const fraction = [&](size_t idx)
    {
        float const value = static_cast<float>(idx) * dt / duration;
        if (value < 0.02f)
            return 0.0f;
        return value > 0.98f ? 1.0f : std::round(value * 100.0f) / 100.0f;
    };
    for (size_t start = 0; start < touched.size();)
    {
        size_t end = start;
        while (end < touched.size() and touched[end] == touched[start])
            ++end;
        if (not touched[start].empty() and static_cast<float>(end - start) * dt >= kShortestTouch)
            out.push_back(
                {.limb = limb,
                 .on = touched[start],
                 .from = fraction(start),
                 .to = fraction(end - 1)});
        start = end;
    }
}

// Where the hands touch the body or each other, and where the feet stay planted while crouching
// or sitting: contacts the emote could list, so characters of other builds keep those touches.
std::vector<EmoteContact> suggestContacts(
    SkinnedModel const &mannequin, std::vector<Sample> const &samples, float dt, float duration)
{
    std::vector<EmoteContact> suggestions;
    if (duration <= 0.0f)
        return suggestions;
    BodyShape const body(mannequin);
    auto const [groundAnkle, standingHips] = standingHeights(mannequin);
    for (size_t side = 0; side != 2; ++side)
    {
        std::vector<std::string> hand;
        std::vector<std::string> foot;
        for (Sample const &sample : samples)
        {
            hand.push_back(touchedBy(mannequin, body, sample, side));
            bool const low = sample.hips.y < 0.8f * standingHips;
            bool const planted = sample.ankle[side].y < groundAnkle + 0.025f;
            foot.emplace_back(low and planted ? "ground" : "");
        }
        std::string const prefix = kSideNames[side];
        addSpans(suggestions, prefix + "Hand", hand, dt, duration);
        addSpans(suggestions, prefix + "Foot", foot, dt, duration);
    }
    return suggestions;
}

} // namespace

std::vector<EmoteContact> suggestContacts(SkinnedModel const &mannequin, AnimationClip const &clip)
{
    float dt = 0.0f;
    std::vector<Sample> const samples = sampleJoints(mannequin, clip, false, dt);
    return suggestContacts(mannequin, samples, dt, clip.duration);
}

MotionReport
checkMotion(SkinnedModel const &mannequin, AnimationClip const &clip, bool loops, bool glides)
{
    MotionReport result;
    float dt = 0.0f;
    std::vector<Sample> const samples = sampleJoints(mannequin, clip, glides, dt);
    auto const [groundAnkle, standingHips] = standingHeights(mannequin);
    size_t const count = samples.size();
    std::vector<std::optional<float>> values(count);
    auto const flag = [&](auto const &measure)
    {
        for (size_t idx = 0; idx != count; ++idx)
            values[idx] = measure(idx);
        return episodes(samples, values, dt);
    };
    // On the ground: low, and not rising or falling (a foot lifting off is not sliding yet).
    auto const plantedAt = [&](size_t idx, size_t side)
    {
        float const height = samples[idx].ankle[side].y;
        float const rise = idx == 0 ? 0.0f : height - samples[idx - 1].ankle[side].y;
        return height < groundAnkle + 0.025f and std::abs(rise) < 0.2f * dt;
    };
    auto const planted = [&](Sample const &sample, size_t side)
    { return sample.ankle[side].y < groundAnkle + 0.025f; };
    // Ground velocity of a planted foot, from the previous moment.
    auto const footVelocity = [&](size_t idx, size_t side) -> std::optional<glm::vec2>
    {
        if (idx == 0 or not plantedAt(idx, side) or not plantedAt(idx - 1, side))
            return std::nullopt;
        glm::vec3 const step = samples[idx].ankle[side] - samples[idx - 1].ankle[side];
        return glm::vec2(step.x, step.z) / dt;
    };
    // Both feet sliding the same way at once: the source moves the whole body (root motion),
    // and baking keeps the body in place, so the feet slide back.
    auto const together = [&](size_t idx)
    {
        std::optional<glm::vec2> const left = footVelocity(idx, kLeft);
        std::optional<glm::vec2> const right = footVelocity(idx, kRight);
        if (not left or not right)
            return false;
        float const fastest = std::max(glm::length(*left), glm::length(*right));
        return fastest > 0.3f and glm::distance(*left, *right) < 0.35f * fastest;
    };
    report(
        result.problems,
        flag(
            [&](size_t idx) -> std::optional<float>
            {
                if (not together(idx))
                    return std::nullopt;
                return glm::length(*footVelocity(idx, kLeft));
            }),
        [&](Episode const &episode)
        {
            return std::format(
                "both feet slide together {} (up to {:.2f} m/s): the source clip probably moves "
                "the whole body (root motion), which baking keeps in place",
                when(episode),
                episode.worst);
        });

    for (size_t side = 0; side != 2; ++side)
    {
        std::string const name = kSideNames[side];
        // Feet sinking into the ground.
        report(
            result.problems,
            flag(
                [&](size_t idx) -> std::optional<float>
                {
                    float const depth = groundAnkle - samples[idx].ankle[side].y;
                    return depth > 0.03f ? std::optional(depth) : std::nullopt;
                }),
            [&](Episode const &episode)
            {
                return std::format(
                    "{} foot sinks up to {:.0f} cm into the ground {}",
                    name,
                    episode.worst * 100.0f,
                    when(episode));
            });
        // A planted foot sliding (on its own: both together is reported above).
        std::vector<Episode> slides = flag(
            [&](size_t idx) -> std::optional<float>
            {
                std::optional<glm::vec2> const velocity = footVelocity(idx, side);
                if (not velocity or together(idx))
                    return std::nullopt;
                float const speed = glm::length(*velocity);
                return speed > 0.3f ? std::optional(speed) : std::nullopt;
            });
        std::erase_if(slides, [](Episode const &episode) { return episode.total < 0.02f; });
        report(
            result.problems,
            slides,
            [&](Episode const &episode)
            {
                return std::format(
                    "{} foot slides while planted {} (up to {:.2f} m/s, {:.0f} cm in all)",
                    name,
                    when(episode),
                    episode.worst,
                    episode.total * 100.0f);
            });
        // Knees bending backwards: the shin swings forwards of the thigh's line.
        report(
            result.problems,
            flag(
                [&](size_t idx) -> std::optional<float>
                {
                    Sample const &sample = samples[idx];
                    glm::vec3 const thigh = glm::normalize(sample.knee[side] - sample.hip[side]);
                    glm::vec3 const shin = sample.ankle[side] - sample.knee[side];
                    glm::vec3 const bend = shin - thigh * glm::dot(shin, thigh);
                    float const angle = angleDegrees(thigh, shin);
                    if (glm::dot(bend, sample.forward) <= 0.0f or angle < 10.0f)
                        return std::nullopt;
                    return angle;
                }),
            [&](Episode const &episode)
            {
                return std::format(
                    "{} knee bends backwards up to {:.0f} degrees {}",
                    name,
                    episode.worst,
                    when(episode));
            });
        // Elbows and knees folding through themselves.
        report(
            result.problems,
            flag(
                [&](size_t idx) -> std::optional<float>
                {
                    Sample const &sample = samples[idx];
                    float const elbow = angleDegrees(
                        sample.elbow[side] - sample.shoulder[side],
                        sample.wrist[side] - sample.elbow[side]);
                    float const knee = angleDegrees(
                        sample.knee[side] - sample.hip[side],
                        sample.ankle[side] - sample.knee[side]);
                    float const worst = std::max(elbow, knee);
                    return worst > 165.0f ? std::optional(worst) : std::nullopt;
                }),
            [&](Episode const &episode)
            {
                return std::format(
                    "{} elbow or knee folds through itself ({:.0f} degrees) {}",
                    name,
                    episode.worst,
                    when(episode));
            });
        // Hands and elbows through the torso.
        report(
            result.problems,
            flag(
                [&](size_t idx) -> std::optional<float>
                {
                    Sample const &sample = samples[idx];
                    float const depth = 0.08f -
                        std::min(distanceToSegment(sample.wrist[side], sample.hips, sample.head),
                                 distanceToSegment(sample.elbow[side], sample.hips, sample.head));
                    return depth > 0.0f ? std::optional(depth) : std::nullopt;
                }),
            [&](Episode const &episode)
            {
                return std::format(
                    "{} arm passes through the torso {} (up to {:.0f} cm deep)",
                    name,
                    when(episode),
                    episode.worst * 100.0f + 8.0f);
            });
    }

    // Limbs, head and body in the ground (joint centres closer to it than the body is thick).
    struct Part
    {
        char const *name;
        float       radius;
        glm::vec3 (*position)(Sample const &);
    };
    std::array<Part, 9> const parts{{
        {"the hips", 0.12f, [](Sample const &s) { return s.hips; }},
        {"the chest", 0.12f, [](Sample const &s) { return s.chest; }},
        {"the head", 0.15f, [](Sample const &s) { return s.head; }},
        {"the left hand", 0.04f, [](Sample const &s) { return s.wrist[kLeft]; }},
        {"the right hand", 0.04f, [](Sample const &s) { return s.wrist[kRight]; }},
        {"the left elbow", 0.045f, [](Sample const &s) { return s.elbow[kLeft]; }},
        {"the right elbow", 0.045f, [](Sample const &s) { return s.elbow[kRight]; }},
        {"the left knee", 0.05f, [](Sample const &s) { return s.knee[kLeft]; }},
        {"the right knee", 0.05f, [](Sample const &s) { return s.knee[kRight]; }},
    }};
    for (Part const &part : parts)
        report(
            result.problems,
            flag(
                [&](size_t idx) -> std::optional<float>
                {
                    float const depth = part.radius - part.position(samples[idx]).y;
                    return depth > 0.02f ? std::optional(depth) : std::nullopt;
                }),
            [&](Episode const &episode)
            {
                return std::format(
                    "{} goes up to {:.0f} cm into the ground {}",
                    part.name,
                    episode.worst * 100.0f,
                    when(episode));
            });

    // Limbs passing through each other.
    report(
        result.problems,
        flag(
            [&](size_t idx) -> std::optional<float>
            {
                Sample const &s = samples[idx];
                float const legs = std::min(
                    segmentDistance(s.knee[kLeft], s.ankle[kLeft], s.knee[kRight], s.ankle[kRight]),
                    segmentDistance(s.hip[kLeft], s.knee[kLeft], s.hip[kRight], s.knee[kRight]));
                return legs < 0.06f ? std::optional(0.06f - legs) : std::nullopt;
            }),
        [&](Episode const &episode)
        { return std::format("the legs pass through each other {}", when(episode)); });
    report(
        result.problems,
        flag(
            [&](size_t idx) -> std::optional<float>
            {
                Sample const &s = samples[idx];
                float const arms = segmentDistance(
                    s.elbow[kLeft], s.wrist[kLeft], s.elbow[kRight], s.wrist[kRight]);
                return arms < 0.05f ? std::optional(0.05f - arms) : std::nullopt;
            }),
        [&](Episode const &episode)
        { return std::format("the forearms pass through each other {}", when(episode)); });

    // Balance: the centre of mass over what touches the ground (feet, and hands or knees on it).
    float worstBalance = 0.0f;
    report(
        result.problems,
        flag(
            [&](size_t idx) -> std::optional<float>
            {
                Sample const &s = samples[idx];
                glm::vec2 const ahead(s.forward.x, s.forward.z);
                glm::vec2 const side(-s.forward.z, s.forward.x);
                std::vector<glm::vec2> support;
                for (size_t foot = 0; foot != 2; ++foot)
                {
                    if (not planted(s, foot))
                        continue;
                    glm::vec2 const ankle(s.ankle[foot].x, s.ankle[foot].z);
                    for (float const along : {-0.06f, 0.18f}) // heel to toes
                        for (float const across : {-0.05f, 0.05f})
                            support.push_back(ankle + ahead * along + side * across);
                }
                for (glm::vec3 const &touch :
                     {s.wrist[kLeft], s.wrist[kRight], s.knee[kLeft], s.knee[kRight]})
                    if (touch.y < 0.09f)
                        for (glm::vec2 const offset :
                             {glm::vec2(-0.04f, -0.04f),
                              glm::vec2(0.04f, -0.04f),
                              glm::vec2(0.04f, 0.04f),
                              glm::vec2(-0.04f, 0.04f)})
                            support.push_back(glm::vec2(touch.x, touch.z) + offset);
                if (support.empty()) // in the air: falling is fine
                    return std::nullopt;
                glm::vec3 const mass = 0.45f * s.hips + 0.30f * s.chest + 0.10f * s.head +
                    0.075f * (s.knee[kLeft] + s.knee[kRight]);
                auto const [distance, nearest] = outside(convexHull(support), {mass.x, mass.z});
                worstBalance = std::max(worstBalance, distance);
                return distance > 0.1f ? std::optional(distance) : std::nullopt;
            }),
        [&](Episode const &episode)
        {
            auto const idx = static_cast<size_t>(std::lround(episode.worstTime / dt));
            Sample const &s = samples[std::min(idx, count - 1)];
            glm::vec3 const mass = 0.45f * s.hips + 0.30f * s.chest + 0.10f * s.head;
            glm::vec2 const feet = 0.5f *
                (glm::vec2(s.ankle[kLeft].x, s.ankle[kLeft].z) +
                 glm::vec2(s.ankle[kRight].x, s.ankle[kRight].z));
            return std::format(
                "off balance by up to {:.0f} cm ({}) {}: it would fall over, unless it sits or "
                "leans on something",
                episode.worst * 100.0f,
                direction(glm::vec2(mass.x, mass.z) - feet, s.forward),
                when(episode));
        },
        0.4f); // a moment off balance is how stepping and dancing work

    // The head turning further than a neck can.
    report(
        result.problems,
        flag(
            [&](size_t idx) -> std::optional<float>
            {
                auto const chest = static_cast<size_t>(mannequin.humanBones.at("spine"));
                auto const head = static_cast<size_t>(mannequin.humanBones.at("head"));
                float const turn =
                    rotationDegrees(samples[idx].rotations[chest], samples[idx].rotations[head]);
                return turn > 85.0f ? std::optional(turn) : std::nullopt;
            }),
        [&](Episode const &episode)
        {
            return std::format(
                "the head turns up to {:.0f} degrees from the chest {}",
                episode.worst,
                when(episode));
        });

    // Bones that snap: far faster in one frame than they usually move, and where a loop restarts.
    std::vector<std::string> names(samples.front().rotations.size());
    for (auto const &[name, node] : mannequin.humanBones)
        names[static_cast<size_t>(node)] = boneName(name);
    float fastest = 0.0f;
    std::string fastestBone;
    float fastestTime = 0.0f;
    for (size_t node = 0; node != names.size(); ++node)
    {
        if (names[node].empty() or count < 3)
            continue;
        std::vector<float> speeds; // degrees per second, per interval
        for (size_t idx = 1; idx != count; ++idx)
            speeds.push_back(
                rotationDegrees(samples[idx - 1].rotations[node], samples[idx].rotations[node]) /
                dt);
        std::vector<float> sorted(speeds.begin(), speeds.end() - (loops ? 1 : 0));
        std::ranges::sort(sorted);
        float const usual = sorted.empty() ? 0.0f : sorted[sorted.size() * 9 / 10];
        for (size_t idx = 0; idx != speeds.size(); ++idx)
        {
            bool const seam = loops and idx + 1 == speeds.size();
            float const turn = speeds[idx] * dt; // degrees in this frame
            if (speeds[idx] > fastest and not seam)
            {
                fastest = speeds[idx];
                fastestBone = names[node];
                fastestTime = samples[idx].time;
            }
            // A snap is a spike: much faster than the frames on either side (a fast but smooth
            // motion such as a punch speeds up and slows down over several frames).
            float const before = idx > 0 ? speeds[idx - 1] : speeds[idx];
            float const after = idx + 1 < speeds.size() ? speeds[idx + 1] : speeds[idx];
            if (seam and speeds[idx] > std::max(3.0f * usual, 360.0f))
                result.problems.push_back(
                    std::format(
                        "pops where the loop restarts: the {} turns {:.0f} degrees in one frame "
                        "(usually at most {:.0f})",
                        names[node],
                        turn,
                        usual * dt));
            else if (not seam and speeds[idx] > std::max(3.0f * std::max(before, after), 400.0f))
                result.problems.push_back(
                    std::format(
                        "the {} snaps {:.0f} degrees in one frame at {:.2f} s",
                        names[node],
                        turn,
                        samples[idx].time));
        }
    }

    // Measurements.
    float lowestHips = std::numeric_limits<float>::max();
    float highestHips = 0.0f;
    size_t bothUp = 0;
    size_t plantedSamples = 0;
    for (Sample const &sample : samples)
    {
        lowestHips = std::min(lowestHips, sample.hips.y);
        highestHips = std::max(highestHips, sample.hips.y);
        bool const anyPlanted = planted(sample, kLeft) or planted(sample, kRight);
        plantedSamples += anyPlanted ? 1 : 0;
        bool const touching = std::ranges::any_of(
            std::array{
                sample.wrist[kLeft], sample.wrist[kRight], sample.knee[kLeft], sample.knee[kRight]},
            [](glm::vec3 const &joint) { return joint.y < 0.09f; });
        if (not anyPlanted and not touching and
            std::min(sample.ankle[kLeft].y, sample.ankle[kRight].y) > groundAnkle + 0.08f)
            ++bothUp;
    }
    float const airborne = static_cast<float>(bothUp) / static_cast<float>(count);
    if (airborne > 0.5f)
        result.problems.push_back(
            std::format(
                "nothing touches the ground for {:.0f}% of the clip: it floats (for a jump, the "
                "game's physics makes the arc)",
                airborne * 100.0f));
    result.notes.push_back(
        std::format(
            "the hips move between {:.0f}% and {:.0f}% of their standing height",
            lowestHips / standingHips * 100.0f,
            highestHips / standingHips * 100.0f));
    result.notes.push_back(
        std::format(
            "a foot is on the ground {:.0f}% of the time, nothing is {:.0f}%",
            static_cast<float>(plantedSamples) / static_cast<float>(count) * 100.0f,
            airborne * 100.0f));
    result.notes.push_back(std::format("most off balance: {:.0f} cm", worstBalance * 100.0f));
    if (not fastestBone.empty())
        result.notes.push_back(
            std::format(
                "fastest bone: the {} at {:.0f} degrees/s ({:.2f} s)",
                fastestBone,
                fastest,
                fastestTime));
    return result;
}

int checkEmotes(std::string const &name)
{
    Mannequin const mannequin = buildMannequin(1.8f); // the height the game uses
    int problems = 0;
    size_t checked = 0;
    for (Emote const &emote : mannequin.emotes)
    {
        if (name != "all" and not emote.name.starts_with(name))
            continue;
        int const clip = mannequin.model.findClip(emote.name);
        if (clip < 0)
            continue;
        AnimationClip const &baked = mannequin.model.clips[static_cast<size_t>(clip)];
        MotionReport const found = checkMotion(mannequin.model, baked, emote.loop, emote.glides);
        log::info(
            "Emote \"{}\" ({:.2f} s, {}): {}",
            emote.name,
            baked.duration,
            emote.loop ? "loops" : "plays once",
            found.problems.empty() ? std::string("looks fine")
                                   : std::format("{} problem(s)", found.problems.size()));
        for (std::string const &problem : found.problems)
            log::info("  problem: {}", problem);
        for (std::string const &note : found.notes)
            log::info("  note: {}", note);
        for (EmoteContact const &contact : suggestContacts(mannequin.model, baked))
        {
            auto const listed = [&](EmoteContact const &known)
            {
                return known.limb == contact.limb and known.from < contact.to and
                    contact.from < known.to;
            };
            if (std::ranges::none_of(emote.contacts, listed))
                log::info(
                    R"(  suggested contact: {{"limb": "{}", "on": "{}", "from": {:.2f}, "to": {:.2f}}})",
                    contact.limb,
                    contact.on,
                    contact.from,
                    contact.to);
        }
        problems += static_cast<int>(found.problems.size());
        ++checked;
    }
    if (checked == 0)
    {
        std::string names;
        for (Emote const &emote : mannequin.emotes)
            names += (names.empty() ? "" : ", ") + emote.name;
        log::error("No emote named {} (the emotes: {})", name, names);
        return -1;
    }
    log::info("Checked {} emote(s): {} problem(s)", checked, problems);
    return problems;
}

} // namespace grphx
