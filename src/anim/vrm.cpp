#include "anim/vrm.hpp"

#include "anim/animation.hpp"
#include "anim/glb.hpp"
#include "anim/json.hpp"

#include <glm/gtc/constants.hpp>

#include <simdjson.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <string_view>
#include <unordered_map>
#include <utility>

namespace grphx
{

namespace
{

using Json = simdjson::simdjson_result<simdjson::dom::element>;
using json::items;
using json::text;

template <typename Value> int index(Value value, size_t count)
{
    uint64_t idx = 0;
    if (value.get_uint64().get(idx) or idx >= count or
        idx > static_cast<uint64_t>(std::numeric_limits<int>::max()))
        return -1;
    return static_cast<int>(idx);
}

float number(Json value, float fallback)
{
    double result = 0.0;
    if (value.get_double().get(result) or std::abs(result) > std::numeric_limits<float>::max())
        return fallback;
    return static_cast<float>(result);
}

glm::vec3 vector(Json value, glm::vec3 fallback = glm::vec3(0))
{
    simdjson::dom::array array;
    if (not value.get_array().get(array) and array.size() == 3)
    {
        return {
            number(value.at(0), fallback.x),
            number(value.at(1), fallback.y),
            number(value.at(2), fallback.z)};
    }
    return {
        number(value["x"], fallback.x),
        number(value["y"], fallback.y),
        number(value["z"], fallback.z)};
}

bool containsWord(std::string_view name, std::string_view word)
{
    std::string lower(name);
    std::ranges::transform(
        lower, lower.begin(), [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
    return lower.contains(word);
}

// Words in bone and spring names that mark soft-tissue helpers of the upper and lower body.
constexpr std::array<std::string_view, 2> kUpperBodyWords{"bust", "breast"};
constexpr std::array<std::string_view, 4> kLowerBodyWords{"jiggle", "glute", "buttock", "hip"};

bool containsAny(std::string_view name, std::span<std::string_view const> words)
{
    return std::ranges::any_of(
        words, [&](std::string_view word) { return containsWord(name, word); });
}

void readHumanoid(SkinnedModel &model, Json vrm, bool legacy)
{
    Json const bones = vrm["humanoid"]["humanBones"];
    if (legacy)
    {
        for (simdjson::dom::element bone : items(bones))
        {
            int const node = index(bone["node"], model.parents.size());
            std::string_view const name = text(bone["bone"]);
            if (node >= 0 and not name.empty())
                model.humanBones.emplace(name, node);
        }
        return;
    }
    simdjson::dom::object object;
    if (bones.get_object().get(object))
        return;
    for (auto const &[name, value] : object)
    {
        int const node = index(value["node"], model.parents.size());
        if (node >= 0)
            model.humanBones.emplace(name, node);
    }
}

using ColliderGroups = std::vector<std::vector<size_t>>;

ColliderGroups readColliders(VrmRig &rig, Json spring, size_t nodes, bool legacy)
{
    ColliderGroups groups;
    std::vector<simdjson::dom::element> const colliders = items(spring["colliders"]);
    std::vector<int> byIndex(colliders.size(), -1);
    for (size_t idx = 0; idx < colliders.size(); ++idx)
    {
        simdjson::dom::element const value = colliders[idx];
        int const node = index(value["node"], nodes);
        if (node < 0)
            continue;
        Json const shape = value["shape"];
        Json const capsule = shape["capsule"];
        bool const isCapsule = not capsule.error();
        Json const collider = isCapsule ? capsule : shape["sphere"];
        float const radius = number(collider["radius"], 0.0f);
        if (radius <= 0.0f)
            continue;
        glm::vec3 const offset = vector(collider["offset"]);
        byIndex[idx] = static_cast<int>(rig.colliders.size());
        rig.colliders.push_back(
            {node, offset, isCapsule ? vector(collider["tail"]) : offset, radius});
    }
    for (simdjson::dom::element group : items(spring["colliderGroups"]))
    {
        std::vector<size_t> &indices = groups.emplace_back();
        if (not legacy)
        {
            for (simdjson::dom::element item : items(group["colliders"]))
            {
                int const id = index(item, byIndex.size());
                if (id >= 0 and byIndex[static_cast<size_t>(id)] >= 0)
                    indices.push_back(static_cast<size_t>(byIndex[static_cast<size_t>(id)]));
            }
            continue;
        }
        int const node = index(group["node"], nodes);
        if (node < 0)
            continue;
        size_t const first = rig.colliders.size();
        for (simdjson::dom::element value : items(group["colliders"]))
        {
            float const radius = number(value["radius"], 0.0f);
            if (radius <= 0.0f)
                continue;
            glm::vec3 offset = vector(value["offset"]);
            offset.z = -offset.z; // VRM 0.x collider offsets use the opposite Z convention.
            indices.push_back(rig.colliders.size());
            rig.colliders.push_back({node, offset, offset, radius});
        }
        // VRM 0.x has only spheres, so limbs are authored as rows of them. Hair and clothing slip
        // through the gaps between neighbours; bridge each close pair with a capsule, as VRM 1.0
        // would.
        size_t const spheres = rig.colliders.size();
        for (size_t idx = first + 1; idx < spheres; ++idx)
        {
            SpringCollider const a = rig.colliders[idx - 1];
            SpringCollider const b = rig.colliders[idx];
            if (glm::length(a.offset - b.offset) < 1.5f * (a.radius + b.radius))
            {
                indices.push_back(rig.colliders.size());
                rig.colliders.push_back({node, a.offset, b.offset, std::min(a.radius, b.radius)});
            }
        }
    }
    return groups;
}

SpringJoint jointSettings(simdjson::dom::element value, int node, bool legacy)
{
    glm::vec3 const gravity = vector(value["gravityDir"], {0.0f, -1.0f, 0.0f});
    return {
        .node = node,
        .gravity = gravity * std::max(0.0f, number(value["gravityPower"], 0.0f)),
        .stiffness = std::max(0.0f, number(value[legacy ? "stiffiness" : "stiffness"], 1.0f)),
        .drag = std::clamp(number(value["dragForce"], 0.5f), 0.0f, 1.0f),
        .radius = std::max(0.0f, number(value["hitRadius"], 0.0f))};
}

// A VRM 0.x bone group lists the roots of its chains, and often several: the left and the right
// bust, separate hair strands. Each root grows its own chain; one chain would jump from one side
// to the other, and its tissue would face sideways instead of out.
std::vector<SpringChain> collectLegacyJoints(
    SkinnedModel const &model, simdjson::dom::element group, std::span<int const> firstChildren)
{
    std::vector<bool> root(model.parents.size(), false);
    for (simdjson::dom::element value : items(group["bones"]))
    {
        int const node = index(value, model.parents.size());
        if (node >= 0)
            root[static_cast<size_t>(node)] = true;
    }
    std::vector<int> owner(model.parents.size(), -1); // the chain's first bone, if any
    std::unordered_map<int, size_t> chainOf;
    std::vector<SpringChain> chains;
    for (int const node : model.order)
    {
        auto const idx = static_cast<size_t>(node);
        int const parent = model.parents[idx];
        if (root[idx] and (parent < 0 or owner[static_cast<size_t>(parent)] < 0))
            owner[idx] = node;
        else if (parent >= 0)
            owner[idx] = owner[static_cast<size_t>(parent)];
        if (owner[idx] < 0)
            continue;
        auto const [entry, added] = chainOf.try_emplace(owner[idx], chains.size());
        if (added)
            chains.emplace_back();
        SpringJoint joint = jointSettings(group, node, true);
        int const child = firstChildren[idx];
        if (child >= 0)
            joint.tail = model.restPose[static_cast<size_t>(child)].translation;
        else
        {
            // Legacy chains also simulate the last joint using a short extrapolated bone.
            NodePose const &rest = model.restPose[idx];
            float const length = glm::length(rest.translation);
            if (length <= 1e-5f)
                continue;
            joint.tail = glm::inverse(rest.rotation) * (rest.translation * (0.07f / length));
        }
        chains[entry->second].joints.push_back(joint);
    }
    return chains;
}

// A VRM 1.0 spring lists parent-then-child joints. A joint that is not the child of the one
// before it starts a chain of its own: some exporters put several roots in one spring.
std::vector<SpringChain> collectJoints(
    SkinnedModel const &model, simdjson::dom::element spring, std::vector<glm::mat4> const &rest)
{
    std::vector<SpringChain> chains;
    int parent = -1;
    SpringJoint settings;
    for (simdjson::dom::element value : items(spring["joints"]))
    {
        int const node = index(value["node"], model.parents.size());
        if (node < 0)
            break;
        if (parent >= 0 and model.parents[static_cast<size_t>(node)] == parent)
        {
            auto const idx = static_cast<size_t>(parent);
            settings.tail = glm::vec3(glm::inverse(rest[idx]) * rest[static_cast<size_t>(node)][3]);
            chains.back().joints.push_back(settings);
        }
        else
            chains.emplace_back();
        settings = jointSettings(value, node, false);
        parent = node;
    }
    return chains;
}

bool matchesBone(SkinnedModel const &model, int node, std::string_view name)
{
    return std::ranges::any_of(
        model.humanBones,
        [&](auto const &bone) { return bone.second == node and bone.first == name; });
}

void configureCollisions(
    SpringChain &chain,
    SkinnedModel &model,
    std::span<std::string const> names,
    std::string_view springName)
{
    chain.upperBody = containsAny(springName, kUpperBodyWords);
    bool hair = containsWord(springName, "hair");

    for (SpringJoint const &joint : chain.joints)
    {
        std::string const &name = names[static_cast<size_t>(joint.node)];
        chain.upperBody = chain.upperBody or containsAny(name, kUpperBodyWords);
        hair = hair or containsWord(name, "hair");
    }
    chain.hair = hair;
    if (chain.upperBody)
        return;

    // Torso- and leg-mounted panels can obstruct the hands. Arm-mounted fabric follows
    // its sleeve attachment; moving that arm away from its own garment would create feedback.
    if (not hair)
        for (SpringJoint const &joint : chain.joints)
        {
            for (int node = joint.node; node >= 0; node = model.parents[static_cast<size_t>(node)])
            {
                auto const anchor = std::ranges::find_if(
                    model.humanBones, [node](auto const &bone) { return bone.second == node; });
                if (anchor == model.humanBones.end())
                    continue;
                std::string const &bone = anchor->first;
                if (bone == "hips" or bone == "spine" or bone == "chest" or bone == "upperChest" or
                    bone.ends_with("UpperLeg") or bone.ends_with("LowerLeg"))
                    model.vrm.outfitContactNodes.push_back(joint.node);
                break;
            }
        }
    for (size_t idx = 0; idx < model.vrm.colliders.size(); ++idx)
    {
        int const node = model.vrm.colliders[idx].node;
        bool const arms = matchesBone(model, node, "leftHand") or
            matchesBone(model, node, "rightHand") or matchesBone(model, node, "leftLowerArm") or
            matchesBone(model, node, "rightLowerArm");
        bool const torso =
            (matchesBone(model, node, "spine") or matchesBone(model, node, "chest") or
             matchesBone(model, node, "upperChest") or matchesBone(model, node, "leftShoulder") or
             matchesBone(model, node, "rightShoulder"));
        bool const legs = not hair and
            (matchesBone(model, node, "leftUpperLeg") or
             matchesBone(model, node, "rightUpperLeg") or
             matchesBone(model, node, "leftLowerLeg") or matchesBone(model, node, "rightLowerLeg"));
        if ((arms or torso or legs) and
            std::ranges::find(chain.colliders, idx) == chain.colliders.end())
            chain.colliders.push_back(idx);
    }
}

// Soft tissue is simulated as a mass on a spring; the chain's rest length is the lever it swings
// on.
void measureDepth(SpringChain &chain, std::vector<glm::mat4> const &rest)
{
    chain.depth = 0.0f;
    for (SpringJoint const &joint : chain.joints)
        chain.depth += glm::length(glm::mat3(rest[static_cast<size_t>(joint.node)]) * joint.tail);
}

enum class Tissue
{
    None,
    Upper,
    Lower,
};

Tissue tissueKind(std::string_view name)
{
    if (containsWord(name, "root") or containsWord(name, "compress") or containsWord(name, "skirt"))
        return Tissue::None;
    if (containsAny(name, kUpperBodyWords))
        return Tissue::Upper;
    if (containsAny(name, kLowerBodyWords))
        return Tissue::Lower;
    return Tissue::None;
}

// Many exporters rig soft-tissue helper bones without listing them in a spring group.
// Simulate those chains too, tuned by natural frequency so that short bones are not rigid.
void inferSoftTissue(
    SkinnedModel &model,
    std::span<std::string const> names,
    std::span<int const> firstChildren,
    std::vector<glm::mat4> const &rest,
    std::vector<bool> &assigned)
{
    constexpr float kSolverRate = 60.0f; // steps per second of the spring solver
    std::vector<bool> humanoid(model.parents.size(), false);
    for (auto const &bone : model.humanBones)
        humanoid[static_cast<size_t>(bone.second)] = true;
    auto const kind = [&](int node)
    {
        auto const idx = static_cast<size_t>(node);
        return humanoid[idx] or assigned[idx] ? Tissue::None : tissueKind(names[idx]);
    };
    for (int const start : model.order)
    {
        Tissue const tissue = kind(start);
        int const parent = model.parents[static_cast<size_t>(start)];
        if (tissue == Tissue::None or
            (parent >= 0 and tissueKind(names[static_cast<size_t>(parent)]) == tissue))
            continue; // not the first bone of a chain
        bool const upper = tissue == Tissue::Upper;
        float const frequency = upper ? 34.0f : 40.0f; // rad/s
        SpringChain chain;
        chain.upperBody = upper;
        chain.tissue = not upper;
        glm::vec3 previous(0.0f);
        for (int node = start; firstChildren[static_cast<size_t>(node)] >= 0;)
        {
            auto const idx = static_cast<size_t>(node);
            int const child = firstChildren[idx];
            auto const childIdx = static_cast<size_t>(child);
            glm::vec3 const bone(rest[childIdx][3] - rest[idx][3]);
            float const length = glm::length(bone);
            // A helper that doubles back (a control at the end of the chain) is not tissue.
            if (kind(child) != tissue or length < 1e-4f or glm::dot(bone, previous) < 0.0f)
                break;
            chain.joints.push_back(
                {.node = node,
                 .tail = model.restPose[childIdx].translation,
                 .stiffness = frequency * frequency * length / kSolverRate,
                 .drag = upper ? 0.06f : 0.08f});
            assigned[idx] = true;
            previous = bone;
            node = child;
        }
        if (chain.joints.empty())
            continue;
        measureDepth(chain, rest);
        model.vrm.springs.push_back(std::move(chain));
    }
}

void readSprings(
    SkinnedModel &model,
    Json spring,
    bool legacy,
    std::span<std::string const> names,
    std::span<int const> firstChildren)
{
    ColliderGroups const groups = readColliders(model.vrm, spring, model.parents.size(), legacy);
    std::vector<glm::mat4> rest;
    computeNodeTransforms(model, model.restPose, rest);
    std::vector<bool> assigned(model.parents.size(), false);
    for (simdjson::dom::element value : items(spring[legacy ? "boneGroups" : "springs"]))
    {
        std::vector<SpringChain> chains = legacy ? collectLegacyJoints(model, value, firstChildren)
                                                 : collectJoints(model, value, rest);
        int const center = index(value["center"], model.parents.size());
        std::string_view const name = text(value[legacy ? "comment" : "name"]);
        for (SpringChain &chain : chains)
        {
            chain.center = center;
            std::erase_if(
                chain.joints,
                [&](SpringJoint const &joint)
                {
                    auto const idx = static_cast<size_t>(joint.node);
                    if (assigned[idx] or glm::dot(joint.tail, joint.tail) <= 1e-10f)
                        return true;
                    assigned[idx] = true;
                    return false;
                });
            if (chain.joints.empty())
                continue;
            for (simdjson::dom::element item : items(value["colliderGroups"]))
            {
                int const id = index(item, groups.size());
                if (id >= 0)
                {
                    std::vector<size_t> const &indices = groups[static_cast<size_t>(id)];
                    chain.colliders.insert(chain.colliders.end(), indices.begin(), indices.end());
                }
            }
            configureCollisions(chain, model, names, name);
            if (chain.upperBody)
                measureDepth(chain, rest);
            model.vrm.springs.push_back(std::move(chain));
        }
    }
    inferSoftTissue(model, names, firstChildren, rest, assigned);
}

std::vector<ExpressionBind> readExpression(Json vrm, bool legacy, Expression expression)
{
    // The preset names in VRM 0.x and in VRM 1.0.
    std::array<std::pair<std::string_view, std::string_view>, 3> constexpr kPresets{{
        {"blink", "blink"},
        {"fun", "relaxed"},
        {"a", "aa"},
    }};
    auto const &[legacyName, name] = kPresets[static_cast<size_t>(expression)];
    std::vector<simdjson::dom::element> binds;
    if (legacy)
    {
        for (simdjson::dom::element group : items(vrm["blendShapeMaster"]["blendShapeGroups"]))
        {
            if (text(group["presetName"]) != legacyName)
                continue;
            binds = items(group["binds"]);
            break;
        }
    }
    else
        binds = items(vrm["expressions"]["preset"][name]["morphTargetBinds"]);

    constexpr auto kIndexLimit = static_cast<size_t>(std::numeric_limits<int>::max());
    std::vector<ExpressionBind> result;
    for (simdjson::dom::element bind : binds)
    {
        int const owner = index(bind[legacy ? "mesh" : "node"], kIndexLimit);
        int const target = index(bind["index"], kIndexLimit);
        float const weight = number(bind["weight"], 0.0f) * (legacy ? 0.01f : 1.0f);
        if (owner >= 0 and target >= 0 and weight > 0.0f)
            result.push_back(
                {legacy ? owner : -1,
                 legacy ? -1 : owner,
                 static_cast<size_t>(target),
                 std::min(weight, 1.0f),
                 expression});
    }
    return result;
}

} // namespace

std::vector<ExpressionBind> loadVrmRig(
    SkinnedModel &model,
    std::filesystem::path const &path,
    std::span<std::string const> names,
    std::span<int const> firstChildren)
{
    simdjson::dom::parser parser;
    std::optional<GlbFile> const file = readGlb(path);
    if (not file or file->json.empty())
        return {};
    Json const extensions = parser.parse(file->json)["extensions"];
    Json const legacy = extensions["VRM"];
    bool const isLegacy = not legacy.error();
    Json const vrm = isLegacy ? legacy : extensions["VRMC_vrm"];
    if (vrm.error())
        return {};
    readHumanoid(model, vrm, isLegacy);
    readSprings(
        model,
        isLegacy ? legacy["secondaryAnimation"] : extensions["VRMC_springBone"],
        isLegacy,
        names,
        firstChildren);
    std::vector<ExpressionBind> binds;
    for (Expression const expression : {Expression::Blink, Expression::Relaxed, Expression::Mouth})
    {
        std::vector<ExpressionBind> const read = readExpression(vrm, isLegacy, expression);
        binds.insert(binds.end(), read.begin(), read.end());
    }
    return binds;
}

} // namespace grphx
