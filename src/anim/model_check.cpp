#include "anim/model_check.hpp"

#include "anim/animation.hpp"
#include "anim/character_pose.hpp"
#include "anim/emote_fit.hpp"
#include "anim/mannequin.hpp"
#include "anim/model_overrides.hpp"
#include "anim/model_report.hpp"
#include "anim/retarget.hpp"
#include "anim/spring_bones.hpp"
#include "core/log.hpp"

#include <glm/gtx/norm.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <format>
#include <limits>
#include <optional>
#include <string_view>
#include <utility>
#include <vector>

namespace grphx
{

namespace
{

constexpr float kModelHeight = 1.6f;     // the game fits characters to this
constexpr float kMannequinHeight = 1.8f; // and plays the mannequin's clips on them
constexpr float kSampleRate = 60.0f;     // simulation steps per second, as in the game
constexpr size_t kSkinEvery = 4;         // the mesh is measured every 4th step
constexpr float kSettleSeconds = 1.0f;   // springs settle on a clip's first pose first
// Skin at a joint stretches as it bends. An edge is broken when it grows to this many times its
// rest length, by this much, between bones that aren't neighbours in the skeleton, or when it
// grows by kTearMetres anywhere.
constexpr float kStretchRatio = 3.0f;
constexpr float kStretchMetres = 0.05f;
constexpr size_t kNeighbourSteps = 3; // bones this close in the skeleton bend skin together
constexpr float kTearMetres = 0.25f;
constexpr float kGroundTolerance = 0.05f;  // metres below the ground that still pass
constexpr float kDeepInside = 0.5f;        // share of a collider's radius: through its core
constexpr float kDeeperThanSettled = 0.3f; // ... and this much deeper than where it settled
constexpr float kJitterSpeed = 0.8f;       // m/s of a spring joint in the idle pose
constexpr size_t kMaxTriangles = 150000;
constexpr double kMaxTextureMegabytes = 256.0;

// What a check of one model found.
struct ModelReport
{
    std::vector<std::string>                    problems;
    std::vector<std::string>                    notes;
    std::vector<std::pair<std::string, size_t>> clips; // problems per clip played
};

// The humanoid bone name of a node if it has one, else the node's name.
std::string boneName(SkinnedModel const &model, int node)
{
    for (auto const &[name, index] : model.humanBones)
        if (index == node)
            return name;
    if (node >= 0 and std::cmp_less(node, model.nodeNames.size()) and
        not model.nodeNames[static_cast<size_t>(node)].empty())
        return model.nodeNames[static_cast<size_t>(node)];
    return std::format("node {}", node);
}

// The node that moves a vertex most.
int mainBone(SkinnedModel const &model, gfx::SkinnedVertex const &vertex)
{
    glm::length_t strongest = 0;
    for (glm::length_t component = 1; component < 4; ++component)
        if (vertex.weights[component] > vertex.weights[strongest])
            strongest = component;
    return model.palette[vertex.joints[strongest]].node;
}

void checkWeights(SkinnedModel const &model, ModelReport &report)
{
    size_t unweighted = 0;
    size_t uneven = 0;
    float worst = 0.0f;
    for (gfx::SkinnedVertex const &vertex : model.mesh.skinnedVertices)
    {
        float const sum = vertex.weights.x + vertex.weights.y + vertex.weights.z + vertex.weights.w;
        if (sum < 1e-4f)
            ++unweighted;
        else if (std::abs(sum - 1.0f) > 0.01f)
        {
            ++uneven;
            worst = std::max(worst, std::abs(sum - 1.0f));
        }
    }
    if (unweighted > 0)
        report.problems.push_back(
            std::format(
                "{} vertices have no bone weights: they collapse to the model's origin",
                unweighted));
    if (uneven > 0)
        report.problems.push_back(
            std::format(
                "{} vertices have bone weights that don't add up to 1 (off by up to {:.2f}): "
                "they shrink or swell as bones move. Normalise the weights in Blender.",
                uneven,
                worst));
}

bool isAncestor(SkinnedModel const &model, int ancestor, int node)
{
    for (int parent = model.parents[static_cast<size_t>(node)]; parent >= 0;
         parent = model.parents[static_cast<size_t>(parent)])
        if (parent == ancestor)
            return true;
    return false;
}

// Humanoid bones that are mapped to nodes in the wrong order point at a broken bone table.
void checkHierarchy(SkinnedModel const &model, ModelReport &report)
{
    constexpr std::array<std::pair<std::string_view, std::string_view>, 9> kChains{{
        {"hips", "spine"},
        {"spine", "head"},
        {"hips", "UpperLeg"},
        {"UpperLeg", "LowerLeg"},
        {"LowerLeg", "Foot"},
        {"spine", "UpperArm"},
        {"UpperArm", "LowerArm"},
        {"LowerArm", "Hand"},
        {"head", "Eye"},
    }};
    auto const find = [&](std::string const &name)
    {
        auto const found = model.humanBones.find(name);
        return found == model.humanBones.end() ? -1 : found->second;
    };
    for (auto const &[upper, lower] : kChains)
        for (std::string_view const side : {"left", "right"})
        {
            // Names starting in capitals are per side: "leftUpperLeg".
            auto const named = [&](std::string_view bone)
            {
                return std::isupper(static_cast<unsigned char>(bone.front()))
                    ? std::format("{}{}", side, bone)
                    : std::string(bone);
            };
            int const parent = find(named(upper));
            int const child = find(named(lower));
            if (parent >= 0 and child >= 0 and not isAncestor(model, parent, child))
                report.problems.push_back(
                    std::format(
                        "the humanoid bone {} is not below {} in the skeleton: the bone table "
                        "maps the wrong nodes",
                        named(lower),
                        named(upper)));
        }
}

// The face expressions the game drives, and whether they move anything.
void checkExpressions(SkinnedModel const &model, ModelReport &report)
{
    std::array<float, 3> largest{}; // blink, relaxed, mouth: the largest vertex offset, metres
    float const scale = glm::length(glm::vec3(model.rootFix[1]));
    for (gfx::SkinnedVertex const &vertex : model.mesh.skinnedVertices)
    {
        largest[0] = std::max(largest[0], glm::length(glm::vec3(vertex.blinkPosition)) * scale);
        largest[1] = std::max(largest[1], glm::length(glm::vec3(vertex.relaxedPosition)) * scale);
        largest[2] = std::max(largest[2], glm::length(glm::vec3(vertex.mouthPosition)) * scale);
    }
    if (largest[0] == 0.0f)
        report.problems.emplace_back("no blink expression: the eyes never close");
    else if (largest[0] < 0.002f)
        report.problems.push_back(
            std::format(
                "the blink moves the eyelids only {:.1f} mm: it won't be visible",
                largest[0] * 1000.0f));
    if (largest[2] == 0.0f)
        report.problems.emplace_back("no mouth-open expression (aa): talking emotes don't move it");
    if (largest[1] == 0.0f)
        report.notes.emplace_back("no relaxed expression: the face stays neutral");
}

void checkBudget(SkinnedModel const &model, ModelReport &report)
{
    size_t const triangles = model.mesh.indices.size() / 3;
    double bytes = 0.0;
    for (gfx::ImageData const &image : model.images) // uncompressed, with mipmaps
        bytes += static_cast<double>(image.width) * image.height * 4.0 * 4.0 / 3.0;
    double const megabytes = bytes / (1024.0 * 1024.0);
    report.notes.push_back(
        std::format(
            "{} vertices, {} triangles, {} joints, {} textures ({:.0f} MB uncompressed)",
            model.mesh.skinnedVertices.size(),
            triangles,
            model.palette.size(),
            model.images.size(),
            megabytes));
    if (triangles > kMaxTriangles)
        report.problems.push_back(
            std::format(
                "{} triangles is over the budget of {}: decimate hair or clothes",
                triangles,
                kMaxTriangles));
    if (megabytes > kMaxTextureMegabytes)
        report.problems.push_back(
            std::format(
                "{:.0f} MB of textures is over the budget of {:.0f} MB: halve the largest",
                megabytes,
                kMaxTextureMegabytes));
}

std::vector<glm::vec3> skin(SkinnedModel const &model, std::vector<glm::mat4> const &palette)
{
    std::vector<glm::vec3> positions;
    positions.reserve(model.mesh.skinnedVertices.size());
    for (size_t idx = 0; idx != model.mesh.skinnedVertices.size(); ++idx)
    {
        gfx::SkinnedVertex const &vertex = model.mesh.skinnedVertices[idx];
        glm::mat4 matrix(0.0f);
        if (gfx::ClothInfluence const *cloth = model.cloth.influence(static_cast<uint32_t>(idx)))
            for (glm::length_t component = 0; component < 4; ++component)
                matrix += palette[cloth->joints[component]] * cloth->weights[component];
        else
            for (glm::length_t component = 0; component < 4; ++component)
                matrix += palette[vertex.joints[component]] * vertex.weights[component];
        positions.emplace_back(model.rootFix * matrix * vertex.position);
    }
    return positions;
}

std::vector<float> edgeLengths(SkinnedModel const &model, std::vector<glm::vec3> const &positions)
{
    std::vector<uint32_t> const &indices = model.mesh.indices;
    std::vector<float> lengths(indices.size());
    for (size_t idx = 0; idx + 2 < indices.size(); idx += 3)
        for (size_t corner = 0; corner < 3; ++corner)
            lengths[idx + corner] = glm::distance(
                positions[indices[idx + corner]], positions[indices[idx + (corner + 1) % 3]]);
    return lengths;
}

// The worst moment of one finding in one clip.
struct Worst
{
    float  value = 0.0f;
    float  time = 0.0f;
    int    bone = -1;
    int    other = -1;  // a second bone involved
    float  rest = 0.0f; // the value at rest
    size_t count = 0;   // how many samples (or triangles) failed
};

void keepWorst(Worst &worst, float value, float time, int bone, int other = -1, float rest = 0.0f)
{
    ++worst.count;
    if (value <= worst.value)
        return;
    worst = {value, time, bone, other, rest, worst.count};
}

// Steps through the skeleton from one node to another; large if they aren't connected.
size_t treeDistance(SkinnedModel const &model, int from, int to)
{
    std::vector<int> ancestors;
    for (int node = from; node >= 0; node = model.parents[static_cast<size_t>(node)])
        ancestors.push_back(node);
    size_t steps = 0;
    for (int node = to; node >= 0; node = model.parents[static_cast<size_t>(node)], ++steps)
        if (auto const found = std::ranges::find(ancestors, node); found != ancestors.end())
            return steps + static_cast<size_t>(found - ancestors.begin());
    return std::numeric_limits<size_t>::max();
}

// The spring joints' positions, in metres.
std::vector<glm::vec3> springPositions(SkinnedModel const &model, Pose const &pose)
{
    std::vector<glm::mat4> nodes;
    computeNodeTransforms(model, pose, nodes);
    std::vector<glm::vec3> positions;
    for (SpringChain const &chain : model.vrm.springs)
        for (SpringJoint const &joint : chain.joints)
            positions.emplace_back(model.rootFix * nodes[static_cast<size_t>(joint.node)][3]);
    return positions;
}

float segmentDistance(glm::vec3 const &point, glm::vec3 const &from, glm::vec3 const &to)
{
    glm::vec3 const along = to - from;
    float const length = glm::length2(along);
    float const t =
        length > 0.0f ? std::clamp(glm::dot(point - from, along) / length, 0.0f, 1.0f) : 0.0f;
    return glm::distance(point, from + t * along);
}

// How deep a spring joint is inside the colliders its chain avoids, as a share of the collider's
// radius (above 0.5: through the body's core, not only grazing it).
float worstInsideCollider(
    SkinnedModel const &model,
    std::vector<glm::mat4> const &nodes,
    SpringChain const &chain,
    glm::vec3 const &position)
{
    float worst = 0.0f;
    float const scale = glm::length(glm::vec3(model.rootFix[1]));
    for (size_t const index : chain.colliders)
    {
        SpringCollider const &collider = model.vrm.colliders[index];
        glm::mat4 const frame = model.rootFix * nodes[static_cast<size_t>(collider.node)];
        float const radius = collider.radius * scale;
        float const distance = segmentDistance(
            position,
            glm::vec3(frame * glm::vec4(collider.offset, 1.0f)),
            glm::vec3(frame * glm::vec4(collider.tail, 1.0f)));
        if (radius > 0.0f)
            worst = std::max(worst, 1.0f - distance / radius);
    }
    return worst;
}

// Plays one of the mannequin's clips on the model, as the game does, and measures what goes
// wrong.
class ClipRun
{
    SkinnedModel const       &d_mannequin;
    SkinnedModel const       &d_model;
    Retarget const           &d_retarget;
    EmoteFit const           &d_fit;
    Emote const              *d_emote = nullptr; // the emote played, for its contacts
    std::vector<float> const &d_restEdges;
    std::vector<bool> const  &d_drawn;           // per vertex: some triangle uses it
    SpringBones               d_springs;
    ClothSim                  d_cloth;
    std::vector<float>        d_settledInside;   // per spring joint, at the first measurement

    public:
        Worst stretch;
        Worst ground;
        Worst springGround;
        Worst springInside;
        Worst jitter;
        bool  exploded = false;

        ClipRun(
            SkinnedModel const &mannequin,
            SkinnedModel const &model,
            Retarget const &retarget,
            EmoteFit const &fit,
            std::vector<float> const &restEdges,
            std::vector<bool> const &drawn) :
            d_mannequin(mannequin),
            d_model(model),
            d_retarget(retarget),
            d_fit(fit),
            d_restEdges(restEdges),
            d_drawn(drawn)
        {
        }

        void play(AnimationClip const &clip, bool idle, Emote const *emote);

    private:
        Pose pose(AnimationClip const &clip, float time, float dt);
        void measureMesh(std::vector<glm::mat4> const &palette, float time);
        void
        measureSprings(Pose const &pose, std::vector<glm::vec3> &previous, float time, bool idle);
};

Pose ClipRun::pose(AnimationClip const &clip, float time, float dt)
{
    Pose source = d_mannequin.restPose;
    sampleClip(clip, time, source);
    EmotePlay play; // fitted to the model, as the game does
    if (d_emote and clip.duration > 0.0f)
        play = {.emote = d_emote, .fraction = time / clip.duration, .weight = 1.0f};
    Pose pose = poseCharacter(d_mannequin, d_model, d_retarget, &d_fit, source, play, 0.0f, 1.0f);
    d_springs.update(pose, d_model, d_model.rootFix, dt);
    return pose;
}

void ClipRun::measureMesh(std::vector<glm::mat4> const &palette, float time)
{
    std::vector<glm::vec3> const positions = skin(d_model, palette);
    std::vector<float> const edges = edgeLengths(d_model, positions);
    std::vector<uint32_t> const &indices = d_model.mesh.indices;
    for (size_t idx = 0; idx + 2 < indices.size(); idx += 3)
        for (size_t corner = 0; corner < 3; ++corner)
        {
            float const rest = d_restEdges[idx + corner];
            float const now = edges[idx + corner];
            if (now - rest < kStretchMetres or now < kStretchRatio * rest)
                continue;
            std::vector<gfx::SkinnedVertex> const &vertices = d_model.mesh.skinnedVertices;
            int const bone = mainBone(d_model, vertices[indices[idx + corner]]);
            int const other = mainBone(d_model, vertices[indices[idx + (corner + 1) % 3]]);
            if (now - rest < kTearMetres and treeDistance(d_model, bone, other) <= kNeighbourSteps)
                continue;
            keepWorst(stretch, now, time, bone, other, rest);
            break;
        }
    float lowest = 0.0f;
    int lowestBone = -1;
    for (size_t idx = 0; idx != positions.size(); ++idx)
        if (d_drawn[idx] and positions[idx].y < lowest) // a vertex no triangle uses isn't seen
        {
            lowest = positions[idx].y;
            lowestBone = mainBone(d_model, d_model.mesh.skinnedVertices[idx]);
        }
    if (-lowest > kGroundTolerance)
        keepWorst(ground, -lowest, time, lowestBone);
}

void ClipRun::measureSprings(
    Pose const &pose, std::vector<glm::vec3> &previous, float time, bool idle)
{
    std::vector<glm::mat4> nodes;
    computeNodeTransforms(d_model, pose, nodes);
    std::vector<glm::vec3> const positions = springPositions(d_model, pose);
    bool const first = d_settledInside.empty();
    if (first)
        d_settledInside.assign(positions.size(), 0.0f);
    size_t joint = 0;
    for (SpringChain const &chain : d_model.vrm.springs)
        for (SpringJoint const &spring : chain.joints)
        {
            glm::vec3 const position = positions[joint];
            float const inside = worstInsideCollider(d_model, nodes, chain, position);
            if (first)
                d_settledInside[joint] = inside;
            // A chain's first joint is fixed to the body; only the ones after it swing.
            bool const fixed = &spring == &chain.joints.front();
            if (not fixed and not std::isfinite(position.x + position.y + position.z))
                exploded = true;
            else if (not fixed)
            {
                if (-position.y > kGroundTolerance)
                    keepWorst(springGround, -position.y, time, spring.node);
                if (inside > kDeepInside and inside > d_settledInside[joint] + kDeeperThanSettled)
                    keepWorst(springInside, inside, time, spring.node);
                if (idle and not previous.empty())
                    if (float const speed = glm::distance(position, previous[joint]) * kSampleRate;
                        speed > kJitterSpeed)
                        keepWorst(jitter, speed, time, spring.node);
            }
            ++joint;
        }
    previous = positions;
}

void ClipRun::play(AnimationClip const &clip, bool idle, Emote const *emote)
{
    d_emote = emote;
    float const dt = 1.0f / kSampleRate;
    d_springs.reset();
    d_cloth.reset(d_model.cloth);
    std::vector<glm::mat4> palette;
    auto const settleSteps = static_cast<size_t>(kSettleSeconds * kSampleRate);
    for (size_t step = 0; step != settleSteps; ++step)
    {
        Pose const settled = pose(clip, 0.0f, dt);
        computePalette(d_model, settled, palette);
        d_cloth.update(
            d_model.cloth, d_model, palette, posedNodes(d_model, settled), glm::mat4(1.0f), dt);
    }
    // Idle plays long enough to see whether the hair comes to rest.
    float const length = idle ? std::max(clip.duration, 4.0f) : std::max(clip.duration, 0.5f);
    auto const steps = static_cast<size_t>(length * kSampleRate);
    std::vector<glm::vec3> previous;
    for (size_t step = 0; step <= steps; ++step)
    {
        float const time = static_cast<float>(step) * dt;
        float const clipTime = clip.duration > 0.0f ? std::fmod(time, clip.duration) : 0.0f;
        Pose const current = pose(clip, clipTime, dt);
        computePalette(d_model, current, palette);
        d_cloth.update(
            d_model.cloth, d_model, palette, posedNodes(d_model, current), glm::mat4(1.0f), dt);
        measureSprings(current, previous, time, idle and time > 1.0f);
        if (step % kSkinEvery != 0)
            continue;
        d_cloth.writeJoints(d_model.cloth, d_model, palette);
        measureMesh(palette, time);
    }
}

// How far the mannequin itself goes into the ground in a clip, scaled to the model's height:
// that much comes from the clip, not from the model.
float clipGroundDepth(SkinnedModel const &mannequin, AnimationClip const &clip)
{
    float deepest = 0.0f;
    std::vector<glm::mat4> palette;
    auto const steps = static_cast<size_t>(clip.duration * kSampleRate / kSkinEvery);
    for (size_t step = 0; step <= steps; ++step)
    {
        float const time = static_cast<float>(step * kSkinEvery) / kSampleRate;
        Pose pose = mannequin.restPose;
        sampleClip(clip, time, pose);
        computePalette(mannequin, pose, palette);
        for (glm::vec3 const &position : skin(mannequin, palette))
            deepest = std::max(deepest, -position.y);
    }
    return deepest * kModelHeight / kMannequinHeight;
}

void reportRun(
    SkinnedModel const &model,
    std::string_view clip,
    ClipRun const &run,
    float clipDepth,
    ModelReport &report)
{
    auto const at = [&](Worst const &worst)
    { return std::format("at {:.2f} s, near {}", worst.time, boneName(model, worst.bone)); };
    if (run.exploded)
        report.problems.push_back(
            std::format("{}: the spring simulation blows up (not a number)", clip));
    if (run.stretch.count > 0)
        report.problems.push_back(
            std::format(
                "{}: skin between {} and {} stretches from {:.0f} to {:.0f} cm at {:.2f} s ({} "
                "triangle samples): vertices weighted to bones far apart, or a seam that tears",
                clip,
                boneName(model, run.stretch.bone),
                boneName(model, run.stretch.other),
                run.stretch.rest * 100.0f,
                run.stretch.value * 100.0f,
                run.stretch.time,
                run.stretch.count));
    if (run.ground.count > 0 and run.ground.value > clipDepth + kGroundTolerance)
        report.problems.push_back(
            std::format(
                "{}: the mesh goes {:.0f} cm into the ground {}{}",
                clip,
                run.ground.value * 100.0f,
                at(run.ground),
                clipDepth > 0.01f
                    ? std::format(" (the clip itself goes {:.0f} cm deep)", clipDepth * 100.0f)
                    : std::string()));
    if (run.springGround.count > 0)
        report.problems.push_back(
            std::format(
                "{}: a spring joint goes {:.0f} cm into the ground {}",
                clip,
                run.springGround.value * 100.0f,
                at(run.springGround)));
    if (run.springInside.count > 0)
        report.problems.push_back(
            std::format(
                "{}: hair or cloth sinks {:.0f}% into a body collider {}: stiffen the chain or "
                "enlarge its colliders",
                clip,
                run.springInside.value * 100.0f,
                at(run.springInside)));
    if (run.jitter.count > 0)
        report.problems.push_back(
            std::format(
                "{}: a spring joint keeps moving at {:.1f} m/s while standing still {}: it "
                "jitters; raise its drag or stiffness",
                clip,
                run.jitter.value,
                at(run.jitter)));
}

// Proportions after fitting the model to the game's height, for judging what the clips show.
// The soft-tissue chains (upper and lower body): their size, so a garment removal can be checked
// against the physics underneath.
void noteSoftTissue(SkinnedModel const &model, ModelReport &report)
{
    std::vector<glm::mat4> rest;
    computeNodeTransforms(model, model.restPose, rest);
    for (SpringChain const &chain : model.vrm.springs)
    {
        std::string_view kind;
        if (chain.upperBody)
            kind = "upper tissue";
        else if (chain.tissue)
            kind = "lower tissue";
        else
            continue;
        float const length = chain.depth > 0.0f ? chain.depth : [&]
        {
            float total = 0.0f;
            for (SpringJoint const &joint : chain.joints)
                total += glm::length(glm::mat3(rest[static_cast<size_t>(joint.node)]) * joint.tail);
            return total;
        }();
        float maxRadius = 0.0f;
        for (SpringJoint const &joint : chain.joints)
            maxRadius = std::max(maxRadius, joint.radius);
        report.notes.push_back(
            std::format(
                "{} chain: {} joints, {:.1f} cm long, hit radius {:.1f} mm",
                kind,
                chain.joints.size(),
                length * 100.0f,
                maxRadius * 1000.0f));
    }
}

void noteProportions(
    SkinnedModel const &model,
    Retarget const &retarget,
    SkinnedModel const &mannequin,
    ModelReport &report)
{
    Pose const pose = retarget.apply(mannequin, model, mannequin.restPose, 0.0f, 0.0f);
    std::vector<glm::mat4> nodes;
    computeNodeTransforms(model, pose, nodes);
    auto const at = [&](char const *bone) -> std::optional<glm::vec3>
    {
        auto const found = model.humanBones.find(bone);
        if (found == model.humanBones.end())
            return std::nullopt;
        return glm::vec3(model.rootFix * nodes[static_cast<size_t>(found->second)][3]);
    };
    std::optional<glm::vec3> const hips = at("hips");
    std::optional<glm::vec3> const head = at("head");
    std::optional<glm::vec3> const leftHand = at("leftHand");
    std::optional<glm::vec3> const rightHand = at("rightHand");
    if (hips and head)
        report.notes.push_back(
            std::format(
                "hips at {:.0f}% and the head bone at {:.0f}% of the height",
                hips->y / kModelHeight * 100.0f,
                head->y / kModelHeight * 100.0f));
    // The game faces +z, so the character's left is +x.
    if (leftHand and rightHand and leftHand->x < rightHand->x)
        report.problems.emplace_back(
            "the left hand ends up on the character's right: left and right are swapped in the "
            "bone table");
}

ModelReport checkModel(SkinnedModel const &model, Mannequin const &mannequin)
{
    ModelReport report;
    checkWeights(model, report);
    checkHierarchy(model, report);
    checkExpressions(model, report);
    checkBudget(model, report);
    std::expected<Retarget, std::string> const retarget = Retarget::create(mannequin.model, model);
    if (not retarget)
    {
        report.problems.push_back(std::format("the game can't animate it: {}", retarget.error()));
        return report;
    }
    noteProportions(model, *retarget, mannequin.model, report);
    noteSoftTissue(model, report);

    // Rest lengths of the mesh's edges, standing in the game's idle pose.
    int const idle = mannequin.model.findClip("Idle");
    Pose source = mannequin.model.restPose;
    if (idle >= 0)
        sampleClip(mannequin.model.clips[static_cast<size_t>(idle)], 0.0f, source);
    std::vector<glm::mat4> palette;
    computePalette(model, retarget->apply(mannequin.model, model, source, 0.0f, 0.0f), palette);
    model.cloth.writeRestJoints(model, palette);
    std::vector<float> const restEdges = edgeLengths(model, skin(model, palette));
    std::vector<bool> drawn(model.mesh.skinnedVertices.size(), false);
    for (uint32_t const vertex : model.mesh.indices)
        drawn[vertex] = true;

    EmoteFit const fit(mannequin.model, model);
    std::vector<std::string> clips{"Idle", "Walking", "Running", "Jump", "Slide"};
    for (Emote const &emote : mannequin.emotes)
        clips.push_back(emote.name);
    for (std::string const &name : clips)
    {
        int const clip = mannequin.model.findClip(name);
        if (clip < 0)
            continue;
        AnimationClip const &played = mannequin.model.clips[static_cast<size_t>(clip)];
        auto const emote = std::ranges::find(
            mannequin.emotes, name, [](Emote const &entry) { return entry.name; });
        ClipRun run(mannequin.model, model, *retarget, fit, restEdges, drawn);
        run.play(played, name == "Idle", emote == mannequin.emotes.end() ? nullptr : &*emote);
        size_t const before = report.problems.size();
        reportRun(model, name, run, clipGroundDepth(mannequin.model, played), report);
        report.clips.emplace_back(name, report.problems.size() - before);
    }
    report.notes.push_back(std::format("played {} clips", clips.size()));
    return report;
}

} // namespace

// A table of the problems per model and clip, to see which emotes suit which characters.
void printGrid(std::vector<std::pair<std::string, ModelReport>> const &reports)
{
    if (reports.empty() or reports.front().second.clips.empty())
        return;
    std::vector<std::pair<std::string, size_t>> const &clips = reports.front().second.clips;
    size_t width = 10;
    for (auto const &[title, report] : reports)
        width = std::max(width, title.size() + 2);
    log::info("Problems per model and clip (. = none):");
    std::string header(width, ' ');
    for (size_t idx = 0; idx != clips.size(); ++idx)
        header += std::format("{:>3}", idx + 1);
    log::info("{}", header);
    for (auto const &[title, report] : reports)
    {
        std::string row = std::format("{:<{}}", title, width);
        for (auto const &[clip, count] : report.clips)
            row += count == 0 ? std::string("  .") : std::format("{:>3}", count);
        log::info("{}", row);
    }
    std::string legend;
    for (size_t idx = 0; idx != clips.size(); ++idx)
        legend += std::format("{}{} {}", idx == 0 ? "" : ", ", idx + 1, clips[idx].first);
    log::info("Clips: {}", legend);
}

int checkModels(std::string const &name)
{
    std::vector<std::filesystem::path> const models = findModels(name == "all" ? "" : name);
    if (models.empty())
    {
        log::error("No model file is or starts with {}", name);
        return -1;
    }
    Mannequin const mannequin = buildMannequin(kMannequinHeight);
    int problems = 0;
    std::vector<std::pair<std::string, ModelReport>> reports;
    for (std::filesystem::path const &path : models)
    {
        std::vector<std::string> variants{""};
        std::ranges::copy(modelVariants(path), std::back_inserter(variants));
        for (std::string const &variant : variants)
        {
            std::string const title = variant.empty()
                ? path.filename().string()
                : std::format("{} (variant {})", path.filename().string(), variant);
            std::expected<SkinnedModel, std::string> const model =
                loadSkinnedModel(path, kModelHeight, false, variant);
            if (not model)
            {
                log::error("Model {}: {}", title, model.error());
                ++problems;
                continue;
            }
            ModelReport const report = checkModel(*model, mannequin);
            log::info(
                "Model {}: {}",
                title,
                report.problems.empty() ? std::string("looks fine")
                                        : std::format("{} problem(s)", report.problems.size()));
            for (std::string const &problem : report.problems)
                log::info("  problem: {}", problem);
            for (std::string const &note : report.notes)
                log::info("  note: {}", note);
            problems += static_cast<int>(report.problems.size());
            reports.emplace_back(title, report);
        }
    }
    if (reports.size() > 1)
        printGrid(reports);
    return problems;
}

} // namespace grphx
