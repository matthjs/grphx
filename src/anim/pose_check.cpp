#include "anim/pose_check.hpp"

#include "anim/animation.hpp"
#include "anim/character_pose.hpp"
#include "anim/emote_fit.hpp"
#include "anim/mannequin.hpp"
#include "anim/model_report.hpp"
#include "anim/retarget.hpp"
#include "anim/skin_surface.hpp"
#include "anim/spring_bones.hpp"
#include "core/log.hpp"

#include <glm/glm.hpp>
#include <simdjson.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <expected>
#include <format>
#include <fstream>
#include <limits>
#include <map>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

namespace grphx
{

namespace
{

constexpr float kModelHeight = 1.6f;     // the game fits characters to this
constexpr float kMannequinHeight = 1.8f; // and plays the mannequin's clips on them
constexpr float kStep = 1.0f / 60.0f;
constexpr float kSettleSeconds = 1.0f; // hair and cloth come to rest in the first pose
constexpr float kNearGround = 0.20f;   // metres: body parts this low are listed
constexpr float kOnGround = 0.015f;    // metres: clothing this low lies on the ground
constexpr float kInsideSkin = 0.005f;  // metres: clothing deeper in the skin goes through it
constexpr float kInsideLimb = 0.01f;   // metres: skin deeper in another limb is listed

// Problems: what the eye catches.
constexpr float kBelowGroundProblem = 0.01f;
constexpr float kInsideLimbProblem = 0.03f;
constexpr size_t kThroughProblem = 20; // clothing vertices in the skin
constexpr float kThroughDepthProblem = 0.01f;
constexpr float kSpreadProblem = 0.15f; // clothing on the ground this far from the body

// The body regions measurements are listed by: fingers count as the hand.
constexpr std::array<std::string_view, 25> kRegions{
    "hips",          "spine",         "chest",         "upperChest",    "neck",
    "head",          "leftShoulder",  "leftUpperArm",  "leftLowerArm",  "leftHand",
    "rightShoulder", "rightUpperArm", "rightLowerArm", "rightHand",     "leftUpperLeg",
    "leftLowerLeg",  "leftFoot",      "leftToes",      "rightUpperLeg", "rightLowerLeg",
    "rightFoot",     "rightToes",     "jaw",           "leftEye",       "rightEye"};

struct Measure
{
    float       value = 0.0f;
    std::string unit; // cm, deg, or empty for a count
};

using Measures = std::map<std::string, Measure, std::less<>>;

// Per node: the region (a node in kRegions) it belongs to, or -1 above them all.
std::vector<int> regionsOf(SkinnedModel const &model)
{
    std::vector<bool> region(model.parents.size(), false);
    for (std::string_view const name : kRegions)
        if (auto const found = model.humanBones.find(std::string(name));
            found != model.humanBones.end())
            region[static_cast<size_t>(found->second)] = true;
    std::vector<int> regions(model.parents.size(), -1);
    for (int const node : model.order)
    {
        auto const idx = static_cast<size_t>(node);
        int const parent = model.parents[idx];
        if (region[idx])
            regions[idx] = node;
        else if (parent >= 0)
            regions[idx] = regions[static_cast<size_t>(parent)];
    }
    return regions;
}

std::map<int, std::string> humanNames(SkinnedModel const &model)
{
    std::map<int, std::string> names;
    for (auto const &[name, node] : model.humanBones)
        names.emplace(node, name);
    return names;
}

int mainBone(SkinnedModel const &model, gfx::SkinnedVertex const &vertex)
{
    glm::length_t strongest = 0;
    for (glm::length_t component = 1; component < 4; ++component)
        if (vertex.weights[component] > vertex.weights[strongest])
            strongest = component;
    return model.palette[vertex.joints[strongest]].node;
}

// The vertices of a posed model, in its own space (as SkinSurface keeps them).
std::vector<glm::vec3> skinVertices(SkinnedModel const &model, std::span<glm::mat4 const> palette)
{
    std::vector<glm::vec3> positions;
    positions.reserve(model.mesh.skinnedVertices.size());
    for (size_t idx = 0; idx != model.mesh.skinnedVertices.size(); ++idx)
    {
        gfx::SkinnedVertex const &vertex = model.mesh.skinnedVertices[idx];
        glm::mat4 matrix;
        if (gfx::ClothInfluence const *cloth = model.cloth.influence(static_cast<uint32_t>(idx)))
            matrix = blendedMatrix(
                palette,
                glm::uvec4(cloth->joints[0], cloth->joints[1], cloth->joints[2], cloth->joints[3]),
                cloth->weights);
        else
            matrix = blendedMatrix(palette, vertex.joints, vertex.weights);
        positions.emplace_back(matrix * vertex.position);
    }
    return positions;
}

struct PlayedPose
{
    Pose                   pose;
    std::vector<glm::mat4> nodes; // metres after the root fix
    std::vector<glm::mat4> palette;
    std::vector<glm::vec3> cloth; // simulated proxy positions, metres
};

float degrees(glm::vec3 from, glm::vec3 to)
{
    float const lengths = glm::length(from) * glm::length(to);
    if (lengths < 1e-8f)
        return 0.0f;
    return glm::degrees(std::acos(std::clamp(glm::dot(from, to) / lengths, -1.0f, 1.0f)));
}

float horizontal(glm::vec3 from, glm::vec3 to)
{
    return glm::length(glm::vec2(to.x - from.x, to.z - from.z));
}

// Plays the emote up to `time` as the game does, hair and cloth simulated along the way.
PlayedPose playEmote(
    Mannequin const &mannequin,
    SkinnedModel const &model,
    Retarget const &retarget,
    EmoteFit const &fit,
    Emote const &emote,
    AnimationClip const &clip,
    float time)
{
    SpringBones springs;
    ClothSim cloth(model.cloth);
    PlayedPose result;
    auto const settleSteps = static_cast<size_t>(kSettleSeconds / kStep);
    auto const steps = static_cast<size_t>(time / kStep);
    for (size_t step = 0; step <= settleSteps + steps; ++step)
    {
        float const clipTime =
            step <= settleSteps ? 0.0f : static_cast<float>(step - settleSteps) * kStep;
        float const at =
            clip.duration > 0.0f ? std::fmod(std::min(clipTime, time), clip.duration) : 0.0f;
        Pose source = mannequin.model.restPose;
        sampleClip(clip, at, source);
        EmotePlay const play{
            .emote = &emote,
            .fraction = clip.duration > 0.0f ? at / clip.duration : 0.0f,
            .weight = 1.0f};
        result.pose =
            poseCharacter(mannequin.model, model, retarget, &fit, source, play, 0.0f, 1.0f);
        springs.update(result.pose, model, model.rootFix, kStep);
        computePalette(model, result.pose, result.palette);
        result.nodes = posedNodes(model, result.pose);
        cloth.update(model.cloth, model, result.palette, result.nodes, glm::mat4(1.0f), kStep);
        cloth.writeJoints(model.cloth, model, result.palette);
    }
    result.cloth.assign(cloth.positions().begin(), cloth.positions().end());
    return result;
}

// Where the legs and arms are: heights, angles and spacing.
void measureLimbs(SkinnedModel const &model, std::vector<glm::vec3> const &joints, Measures &out)
{
    auto const joint = [&](std::string const &name) -> std::optional<glm::vec3>
    {
        auto const found = model.humanBones.find(name);
        if (found == model.humanBones.end())
            return std::nullopt;
        return joints[static_cast<size_t>(found->second)];
    };
    glm::vec3 const up(0.0f, 1.0f, 0.0f);
    for (std::string const side : {"left", "right"})
    {
        std::optional<glm::vec3> const hip = joint(side + "UpperLeg");
        std::optional<glm::vec3> const knee = joint(side + "LowerLeg");
        std::optional<glm::vec3> const ankle = joint(side + "Foot");
        if (hip and knee and ankle)
        {
            out[side + " knee height"] = {100.0f * knee->y, "cm"};
            out[side + " ankle height"] = {100.0f * ankle->y, "cm"};
            out[side + " thigh from vertical"] = {degrees(*hip - *knee, up), "deg"};
            out[side + " knee bend"] = {degrees(*knee - *hip, *ankle - *knee), "deg"};
            out[side + " shin slope"] = {90.0f - degrees(*knee - *ankle, up), "deg"};
        }
        std::optional<glm::vec3> const shoulder = joint(side + "UpperArm");
        std::optional<glm::vec3> const elbow = joint(side + "LowerArm");
        std::optional<glm::vec3> const wrist = joint(side + "Hand");
        if (shoulder and elbow and wrist)
        {
            out[side + " elbow height"] = {100.0f * elbow->y, "cm"};
            out[side + " wrist height"] = {100.0f * wrist->y, "cm"};
        }
    }
    for (std::string const part : {"UpperLeg", "LowerLeg", "Foot"})
    {
        std::optional<glm::vec3> const left = joint("left" + part);
        std::optional<glm::vec3> const right = joint("right" + part);
        if (left and right)
            out[std::format("{} apart", part)] = {100.0f * horizontal(*left, *right), "cm"};
    }
    if (std::optional<glm::vec3> const hips = joint("hips"))
        out["hips height"] = {100.0f * hips->y, "cm"};
    if (std::optional<glm::vec3> const head = joint("head"))
        out["head height"] = {100.0f * head->y, "cm"};
}

// The regions a body part spans or joins (the torso: the spine up to the neck, and the hips,
// shoulders and head at its ends): their skin belongs in or against the part's rough shape.
std::vector<int>
joinedRegions(SkinnedModel const &model, std::pair<int, int> bones, std::vector<int> const &regions)
{
    auto const parentRegion = [&](int node)
    {
        int const parent = model.parents[static_cast<size_t>(node)];
        return parent < 0 ? -1 : regions[static_cast<size_t>(parent)];
    };
    auto const [from, to] = bones;
    std::vector<int> spanned{regions[static_cast<size_t>(from)]};
    auto const parent = [&](int node) { return model.parents[static_cast<size_t>(node)]; };
    if (to >= 0)
        for (int node = parent(to); node >= 0 and node != from; node = parent(node))
            if (regions[static_cast<size_t>(node)] == node)
                spanned.push_back(node);
    std::vector<int> joined = spanned;
    joined.push_back(parentRegion(from));
    if (to >= 0)
        joined.push_back(to);
    for (size_t node = 0; node != model.parents.size(); ++node)
        if (std::cmp_equal(regions[node], node) and
            std::ranges::find(spanned, parentRegion(static_cast<int>(node))) != spanned.end())
            joined.push_back(static_cast<int>(node));
    return joined;
}

// How low each body part's skin comes, and how far it sinks into the ground or other limbs.
void measureSkin(
    SkinnedModel const &model,
    std::vector<glm::vec3> const &metres,
    std::vector<glm::vec3> const &joints,
    PrimitiveRange const &skin,
    Measures &out,
    std::vector<std::string> &problems)
{
    std::vector<int> const regions = regionsOf(model);
    std::map<int, std::string> const names = humanNames(model);
    std::map<int, float> lowest;
    float deepest = 0.0f;
    BodyShape const shape(model);
    struct Part
    {
        std::string_view name;
        int              node = -1;
        PartFrame        frame;
        std::vector<int> joined; // regions whose skin belongs in it
    };
    std::vector<Part> parts;
    for (std::string_view const name : kContactTargets)
        if (std::optional<PartFrame> const frame = shape.frame(model, joints, name))
            parts.push_back(
                {name,
                 model.humanBones.at(std::string(name)),
                 *frame,
                 joinedRegions(model, shape.bones(name), regions)});
    std::vector<bool> drawn(metres.size(), false); // a vertex no triangle uses isn't seen
    for (uint32_t const vertex : model.mesh.indices)
        drawn[vertex] = true;
    std::map<std::pair<int, int>, float> inside; // (region, part node) -> deepest, metres
    for (uint32_t vertex = skin.first; vertex < skin.first + skin.count; ++vertex)
    {
        if (not drawn[vertex])
            continue;
        glm::vec3 const point = metres[vertex];
        int const region =
            regions[static_cast<size_t>(mainBone(model, model.mesh.skinnedVertices[vertex]))];
        if (region < 0)
            continue;
        auto const [low, added] = lowest.emplace(region, point.y);
        if (not added)
            low->second = std::min(low->second, point.y);
        deepest = std::max(deepest, -point.y);
        for (Part const &part : parts)
        {
            if (std::ranges::find(part.joined, region) != part.joined.end())
                continue;
            float const depth = -shape.clearance(part.frame, part.name, point);
            if (depth <= kInsideLimb)
                continue;
            float &worst = inside[{region, part.node}];
            worst = std::max(worst, depth);
        }
    }
    // How far the skin reaches below the knees and ankles: about the leg's thickness, unless the
    // skin folds in as the joint bends.
    for (std::string const side : {"left", "right"})
        for (auto const &[bone, label, part] :
             {std::tuple(side + "LowerLeg", " knee", side + "LowerLeg"),
              std::tuple(side + "Foot", " ankle", side + "LowerLeg")})
        {
            auto const found = model.humanBones.find(bone);
            if (found == model.humanBones.end())
                continue;
            glm::vec3 const joint = joints[static_cast<size_t>(found->second)];
            float const reach = 2.0f * shape.radius(part);
            float under = 0.0f;
            for (uint32_t vertex = skin.first; vertex < skin.first + skin.count; ++vertex)
                if (drawn[vertex] and glm::distance(metres[vertex], joint) < reach)
                    under = std::max(under, joint.y - metres[vertex].y);
            out[side + label + " skin under the joint"] = {100.0f * under, "cm"};
            out[side + label + " thickness at rest"] = {100.0f * shape.radius(part), "cm"};
        }
    for (auto const &[region, height] : lowest)
        if (height < kNearGround)
            out[std::format("{} lowest", names.at(region))] = {100.0f * height, "cm"};
    out["skin below the ground"] = {100.0f * deepest, "cm"};
    if (deepest > kBelowGroundProblem)
        problems.push_back(std::format("skin is {:.1f} cm in the ground", 100.0f * deepest));
    for (auto const &[pair, depth] : inside)
    {
        std::string const name =
            std::format("{} in the {}", names.at(pair.first), names.at(pair.second));
        out[name] = {100.0f * depth, "cm"};
        if (depth > kInsideLimbProblem)
            problems.push_back(std::format("{} by {:.1f} cm", name, 100.0f * depth));
    }
}

// Clothing inside the skin, lying on the ground, and far from the body.
void measureClothing(
    SkinnedModel const &model,
    std::vector<glm::vec3> const &posed,
    std::vector<glm::vec3> const &metres,
    Measures &out,
    std::vector<std::string> &problems)
{
    SkinSurface const rest(model, model.primitives, model.skinPrimitive);
    if (not rest.found())
        return;
    std::vector<glm::vec3> offsets(posed.size());
    for (uint32_t vertex = 0; vertex < posed.size(); ++vertex)
        offsets[vertex] = posed[vertex] - rest.position(vertex);
    SkinSurface const skin = rest.moved(offsets);
    std::vector<bool> const hair = springJoints(model, isHair);
    std::vector<glm::vec3> lowSkin; // skin near the ground, metres
    for (uint32_t vertex = 0; vertex < posed.size(); ++vertex)
        if (skin.onSkin(vertex) and metres[vertex].y < kNearGround)
            lowSkin.push_back(metres[vertex]);

    // The body's own parts (the head, ears, eyes) are weighted to the head; they overlap the
    // torso at the neck by design. Only what hangs on the body is clothing.
    std::vector<int> const regions = regionsOf(model);
    std::vector<int> bodyParts;
    for (std::string_view const name : {"head", "jaw", "leftEye", "rightEye"})
        if (auto const found = model.humanBones.find(std::string(name));
            found != model.humanBones.end())
            bodyParts.push_back(found->second);
    size_t through = 0;
    size_t throughCloth = 0;
    float deepest = 0.0f;
    float deepestCloth = 0.0f;
    int deepestRegion = -1;
    int deepestClothRegion = -1;
    float farthest = 0.0f;
    size_t onGround = 0;
    float spread = 0.0f;
    for (uint32_t vertex = 0; vertex < posed.size(); ++vertex)
    {
        if (skin.onSkin(vertex) or not skin.drawn(vertex) or
            jointShare(model.mesh.skinnedVertices[vertex], hair) >= 0.05f)
            continue;
        if (std::ranges::find(
                bodyParts,
                regions[static_cast<size_t>(
                    mainBone(model, model.mesh.skinnedVertices[vertex]))]) != bodyParts.end())
            continue;
        if (std::optional<SkinSample> const sample = skin.nearest(vertex))
        {
            float const height = sample->height / skin.metre();
            if (height < -kInsideSkin)
            {
                // Clothing modeled partly inside the body (a close fit) is the model's
                // business; this checks what the pose does to it.
                std::optional<SkinSample> const before = rest.nearest(vertex);
                float const start = before ? before->height / rest.metre() : 0.0f;
                if (start >= -kInsideSkin)
                {
                    ++through;
                    if (-height > deepest)
                    {
                        deepest = -height;
                        deepestRegion = skin.region(sample->corners[0]);
                    }
                    if (model.cloth.influence(vertex))
                    {
                        ++throughCloth;
                        if (-height > deepestCloth)
                        {
                            deepestCloth = -height;
                            deepestClothRegion = skin.region(sample->corners[0]);
                        }
                    }
                }
            }
            farthest = std::max(
                farthest, glm::distance(posed[vertex], skin.onSurface(*sample)) / skin.metre());
        }
        if (metres[vertex].y >= kOnGround)
            continue;
        ++onGround;
        float nearest = std::numeric_limits<float>::max();
        for (glm::vec3 const &point : lowSkin)
            nearest = std::min(nearest, horizontal(point, metres[vertex]));
        if (not lowSkin.empty())
            spread = std::max(spread, nearest);
    }
    out["clothing in the skin"] = {static_cast<float>(through), ""};
    out["clothing deepest in the skin"] = {100.0f * deepest, "cm"};
    out["cloth vertices in the skin"] = {static_cast<float>(throughCloth), ""};
    out["cloth deepest in the skin"] = {100.0f * deepestCloth, "cm"};
    std::map<int, std::string> const names = humanNames(model);
    if (deepestRegion >= 0 and names.contains(deepestRegion))
        out[std::format("clothing deepest near the {}", names.at(deepestRegion))] = {
            100.0f * deepest, "cm"};
    if (deepestClothRegion >= 0 and names.contains(deepestClothRegion))
        out[std::format("cloth deepest near the {}", names.at(deepestClothRegion))] = {
            100.0f * deepestCloth, "cm"};
    out["clothing farthest from the body"] = {100.0f * farthest, "cm"};
    out["clothing on the ground"] = {static_cast<float>(onGround), ""};
    out["clothing spread on the ground"] = {100.0f * spread, "cm"};
    if (through > kThroughProblem and deepest > kThroughDepthProblem)
        problems.push_back(
            std::format(
                "the body comes through the clothing ({} vertices, {:.1f} cm)",
                through,
                100.0f * deepest));
    if (spread > kSpreadProblem)
        problems.push_back(
            std::format("clothing spreads {:.0f} cm from the body on the ground", 100.0f * spread));
}

void save(
    std::filesystem::path const &path,
    PoseCheckOptions const &options,
    float time,
    Measures const &measures)
{
    std::ofstream file(path);
    file << std::format(
        "{{\n    \"emote\": \"{}\",\n    \"character\": \"{}\",\n    \"time\": {},\n"
        "    \"measures\": {{\n",
        options.emote,
        options.character,
        time);
    size_t written = 0;
    for (auto const &[name, measure] : measures)
        file << std::format(
            "        \"{}\": {}{}\n", name, measure.value, ++written == measures.size() ? "" : ",");
    file << "    }\n}\n";
    if (not file)
        log::error("Cannot write {}", path.string());
    else
        log::info("Saved the measures to {}", path.string());
}

std::expected<std::map<std::string, float, std::less<>>, std::string>
load(std::filesystem::path const &path)
{
    simdjson::dom::parser parser;
    simdjson::dom::element document;
    if (auto const error = parser.load(path.string()).get(document))
        return std::unexpected(
            std::format("{}: {}", path.string(), simdjson::error_message(error)));
    simdjson::dom::object measures;
    if (document["measures"].get_object().get(measures))
        return std::unexpected(std::format("{}: no \"measures\"", path.string()));
    std::map<std::string, float, std::less<>> values;
    for (auto const field : measures)
    {
        double value = 0.0;
        if (field.value.get_double().get(value))
            continue;
        values.emplace(std::string(field.key), static_cast<float>(value));
    }
    return values;
}

void print(Measures const &measures, std::map<std::string, float, std::less<>> const *before)
{
    for (auto const &[name, measure] : measures)
    {
        std::string const unit = measure.unit.empty() ? "" : " " + measure.unit;
        if (not before)
        {
            log::info("  {}: {:.1f}{}", name, measure.value, unit);
            continue;
        }
        auto const found = before->find(name);
        if (found == before->end())
            log::info("  {}: {:.1f}{} (new)", name, measure.value, unit);
        else if (std::abs(measure.value - found->second) < 0.05f)
            log::info("  {}: {:.1f}{}", name, measure.value, unit);
        else
            log::info(
                "  {}: {:.1f} -> {:.1f}{} ({:+.1f})",
                name,
                found->second,
                measure.value,
                unit,
                measure.value - found->second);
    }
    if (before)
        for (auto const &[name, value] : *before)
            if (not measures.contains(name))
                log::info("  {}: {:.1f} (gone)", name, value);
}

} // namespace

int checkPose(PoseCheckOptions const &options)
{
    std::vector<std::filesystem::path> const models = findModels(options.character);
    if (models.empty())
    {
        log::error("No model file is or starts with {}", options.character);
        return -1;
    }
    Mannequin const mannequin = buildMannequin(kMannequinHeight);
    auto const emote = std::ranges::find_if(
        mannequin.emotes,
        [&](Emote const &entry) { return entry.name.starts_with(options.emote); });
    int const clipIndex =
        emote == mannequin.emotes.end() ? -1 : mannequin.model.findClip(emote->name);
    if (clipIndex < 0)
    {
        log::error("No emote starts with {}", options.emote);
        return -1;
    }
    AnimationClip const &clip = mannequin.model.clips[static_cast<size_t>(clipIndex)];
    std::expected<SkinnedModel, std::string> const model =
        loadSkinnedModel(models.front(), kModelHeight);
    if (not model)
    {
        log::error("{}", model.error());
        return -1;
    }
    std::expected<Retarget, std::string> const retarget = Retarget::create(mannequin.model, *model);
    if (not retarget)
    {
        log::error("The game can't animate {}: {}", models.front().string(), retarget.error());
        return -1;
    }
    EmoteFit const fit(mannequin.model, *model);
    float const time = options.time.value_or(0.5f * clip.duration);
    PlayedPose const played = playEmote(mannequin, *model, *retarget, fit, *emote, clip, time);

    std::vector<glm::vec3> const posed = skinVertices(*model, played.palette);
    std::vector<glm::vec3> metres;
    metres.reserve(posed.size());
    for (glm::vec3 const &point : posed)
        metres.emplace_back(model->rootFix * glm::vec4(point, 1.0f));
    std::vector<glm::vec3> joints;
    joints.reserve(played.nodes.size());
    for (glm::mat4 const &node : played.nodes)
        joints.emplace_back(node[3]);
    Measures measures;
    std::vector<std::string> problems;
    measureLimbs(*model, joints, measures);
    if (model->skinPrimitive)
        measureSkin(
            *model, metres, joints, model->primitives[*model->skinPrimitive], measures, problems);
    measureClothing(*model, posed, metres, measures, problems);
    if (not model->cloth.empty())
    {
        measures["cloth proxy points"] = {static_cast<float>(model->cloth.size()), ""};
        measures["cloth bound vertices"] = {static_cast<float>(model->cloth.boundVertices()), ""};
        measures["cloth binding error"] = {100.0f * model->cloth.restError(), "cm"};
        ClothPenetration const inside =
            clothPenetration(model->cloth, *model, played.nodes, played.cloth);
        measures["cloth proxies in the body"] = {static_cast<float>(inside.points), ""};
        measures["cloth proxy deepest in the body"] = {100.0f * inside.deepest, "cm"};
        if (model->cloth.restError() > 0.02f)
            problems.push_back(
                std::format(
                    "cloth binding moves a vertex {:.1f} cm at rest",
                    100.0f * model->cloth.restError()));
    }

    std::optional<std::map<std::string, float, std::less<>>> before;
    if (options.compare)
    {
        auto loaded = load(*options.compare);
        if (not loaded)
            log::error("{}", loaded.error());
        else
            before = std::move(*loaded);
    }
    log::info(
        "Pose {} at {:.2f} s on {}{}:",
        emote->name,
        time,
        models.front().filename().string(),
        before and options.compare
            ? std::format(" (before -> now, from {})", options.compare.value().string())
            : "");
    print(measures, before ? &*before : nullptr);
    for (std::string const &problem : problems)
        log::info("  problem: {}", problem);
    if (problems.empty())
        log::info("  looks fine");
    if (options.save)
        save(*options.save, options, time, measures);
    return static_cast<int>(problems.size());
}

} // namespace grphx
