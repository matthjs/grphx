#include "anim/animation.hpp"

#include "core/log.hpp"

#include <fastgltf/core.hpp>
#include <fastgltf/glm_element_traits.hpp>
#include <fastgltf/tools.hpp>
#include <fastgltf/types.hpp>
#include <glm/gtc/matrix_transform.hpp>

#include <stb_image.h>

#include <algorithm>
#include <cctype>
#include <cstring>
#include <fstream>
#include <limits>
#include <regex>
#include <span>

namespace grphx
{

int SkinnedModel::findClip(std::string_view name) const
{
    for (size_t idx = 0; idx < clips.size(); ++idx)
        if (clips[idx].name == name)
            return static_cast<int>(idx);
    return -1;
}

namespace
{

glm::mat4 localMatrix(NodePose const &p)
{
    return glm::translate(glm::mat4(1.0f), p.translation) * glm::mat4_cast(p.rotation) *
        glm::scale(glm::mat4(1.0f), p.scale);
}

template <class T> std::vector<T> readAccessor(fastgltf::Asset const &asset, size_t accessorIndex)
{
    auto const &accessor = asset.accessors[accessorIndex];
    std::vector<T> result(accessor.count);
    for (size_t idx = 0; idx < accessor.count; ++idx)
        result[idx] = fastgltf::getAccessorElement<T>(asset, accessor, idx);
    return result;
}

// Decodes a PNG / JPEG image embedded in (or loaded alongside) the glTF file.
std::optional<gfx::ImageData>
decodeImage(fastgltf::Asset const &asset, fastgltf::Image const &image)
{
    std::span<std::byte const> bytes;
    std::visit(
        fastgltf::visitor{
            [&](fastgltf::sources::BufferView const &view)
            { bytes = fastgltf::DefaultBufferDataAdapter{}(asset, view.bufferViewIndex); },
            [&](fastgltf::sources::Array const &array)
            { bytes = {array.bytes.data(), array.bytes.size()}; },
            [&](fastgltf::sources::Vector const &vector) { bytes = vector.bytes; },
            [](auto const &) {}},
        image.data);
    if (bytes.empty())
        return std::nullopt;

    int width = 0;
    int height = 0;
    int channels = 0;
    stbi_uc *pixels = stbi_load_from_memory(
        reinterpret_cast<stbi_uc const *>(bytes.data()),
        static_cast<int>(bytes.size()),
        &width,
        &height,
        &channels,
        4);
    if (not pixels)
        return std::nullopt;
    gfx::ImageData result{
        static_cast<uint32_t>(width),
        static_cast<uint32_t>(height),
        std::vector<uint8_t>(pixels, pixels + static_cast<size_t>(width) * height * 4)};
    stbi_image_free(pixels);
    return result;
}

// The glTF JSON text: the first chunk of a binary file, or the whole file.
std::string readGltfJson(std::filesystem::path const &path)
{
    std::ifstream file(path, std::ios::binary);
    std::string content{std::istreambuf_iterator<char>(file), {}};
    if (content.size() < 20 or not content.starts_with("glTF"))
        return content;
    uint32_t length = 0;
    std::memcpy(&length, content.data() + 12, sizeof(length));
    return content.substr(20, length);
}

// The text from `open` up to its matching closing bracket.
std::string_view bracketed(std::string_view text, size_t open)
{
    char const opening = text[open];
    char const closing = opening == '{' ? '}' : ']';
    int depth = 0;
    for (size_t idx = open; idx != text.size(); ++idx)
        if (text[idx] == opening)
            ++depth;
        else if (text[idx] == closing and --depth == 0)
            return text.substr(open, idx - open + 1);
    return {};
}

// VRM files list their humanoid bones: VRM 1.0 as {"hips": {"node": 3}, ...}, VRM 0.x as
// [{"bone": "hips", "node": 3, ...}, ...].
std::unordered_map<std::string, int> vrmHumanBones(std::string const &json)
{
    std::unordered_map<std::string, int> bones;
    size_t const key = json.find("\"humanBones\"");
    if (key == std::string::npos)
        return bones;
    size_t const open = json.find_first_of("{[", key);
    if (open == std::string::npos)
        return bones;
    std::string const region(bracketed(json, open));

    std::regex const vrm1(R"re("(\w+)"\s*:\s*\{\s*"node"\s*:\s*(\d+))re");
    std::regex const vrm0Entry(R"re(\{[^{}]*\})re");
    std::regex const vrm0Bone(R"re("bone"\s*:\s*"(\w+)")re");
    std::regex const vrm0Node(R"re("node"\s*:\s*(\d+))re");
    if (region.front() == '{')
        for (std::sregex_iterator it(region.begin(), region.end(), vrm1), end; it != end; ++it)
            bones[(*it)[1].str()] = std::stoi((*it)[2].str());
    else
        for (std::sregex_iterator it(region.begin(), region.end(), vrm0Entry), end; it != end; ++it)
        {
            std::string const entry = it->str();
            std::smatch bone;
            std::smatch node;
            if (std::regex_search(entry, bone, vrm0Bone) and
                std::regex_search(entry, node, vrm0Node))
                bones[bone[1].str()] = std::stoi(node[1].str());
        }
    return bones;
}

// Without a VRM table, recognise the usual bone names (VRoid, Mixamo, Blender rigify-style).
std::unordered_map<std::string, int> humanBonesByName(std::vector<std::string> const &names)
{
    struct Alias
    {
        char const *bone;
        std::initializer_list<char const *> names;
    };
    static Alias const aliases[] = {
        {"hips", {"hips", "pelvis", "chips"}},
        {"spine", {"spine", "cspine"}},
        {"head", {"head", "chead"}},
        {"leftUpperArm", {"leftupperarm", "leftarm", "lupperarm", "upperarml"}},
        {"leftLowerArm", {"leftlowerarm", "leftforearm", "llowerarm", "forearml", "lowerarml"}},
        {"leftHand", {"lefthand", "lhand", "handl"}},
        {"rightUpperArm", {"rightupperarm", "rightarm", "rupperarm", "upperarmr"}},
        {"rightLowerArm", {"rightlowerarm", "rightforearm", "rlowerarm", "forearmr", "lowerarmr"}},
        {"rightHand", {"righthand", "rhand", "handr"}},
        {"leftUpperLeg", {"leftupperleg", "leftupleg", "lupperleg", "thighl", "upperlegl"}},
        {"leftLowerLeg", {"leftlowerleg", "leftleg", "llowerleg", "shinl", "lowerlegl"}},
        {"leftFoot", {"leftfoot", "lfoot", "footl"}},
        {"rightUpperLeg", {"rightupperleg", "rightupleg", "rupperleg", "thighr", "upperlegr"}},
        {"rightLowerLeg", {"rightlowerleg", "rightleg", "rlowerleg", "shinr", "lowerlegr"}},
        {"rightFoot", {"rightfoot", "rfoot", "footr"}},
    };
    // "mixamorig:LeftArm" -> "leftarm", "J_Bip_L_UpperArm" -> "lupperarm", "upper_arm.L" ->
    // "upperarml".
    auto const normalize = [](std::string name)
    {
        for (char const *prefix : {"mixamorig:", "mixamorig_", "J_Bip_", "j_bip_", "DEF-"})
            if (name.starts_with(prefix))
                name.erase(0, std::strlen(prefix));
        std::string result;
        for (char const ch : name)
            if (std::isalnum(static_cast<unsigned char>(ch)))
                result += static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        return result;
    };

    std::unordered_map<std::string, int> bones;
    for (size_t idx = 0; idx != names.size(); ++idx)
    {
        std::string const name = normalize(names[idx]);
        for (Alias const &alias : aliases)
            for (char const *candidate : alias.names)
                if (name == candidate and not bones.contains(alias.bone))
                    bones[alias.bone] = static_cast<int>(idx);
    }
    return bones;
}

} // namespace

std::expected<SkinnedModel, std::string>
loadSkinnedModel(std::filesystem::path const &path, float targetHeight)
{
    auto data = fastgltf::GltfDataBuffer::FromPath(path);
    if (data.error() != fastgltf::Error::None)
        return std::unexpected(std::format("Cannot read {}", path.string()));

    // Extensions VRM files commonly declare; the parser refuses files that require unknown ones.
    fastgltf::Parser parser(
        fastgltf::Extensions::KHR_texture_transform | fastgltf::Extensions::KHR_materials_unlit |
        fastgltf::Extensions::KHR_mesh_quantization |
        fastgltf::Extensions::KHR_materials_emissive_strength);
    auto loaded = parser.loadGltf(
        data.get(),
        path.parent_path(),
        fastgltf::Options::LoadExternalBuffers | fastgltf::Options::LoadExternalImages |
            fastgltf::Options::DecomposeNodeMatrices);
    if (loaded.error() != fastgltf::Error::None)
        return std::unexpected(
            std::format(
                "Cannot parse {}: {}",
                path.filename().string(),
                fastgltf::getErrorMessage(loaded.error())));
    fastgltf::Asset const &asset = loaded.get();

    SkinnedModel model;

    // --- Textures ---
    std::vector<int> imageSlot(asset.images.size(), -1); // image -> index in model.images
    for (size_t idx = 0; idx != asset.images.size(); ++idx)
    {
        std::optional<gfx::ImageData> image = decodeImage(asset, asset.images[idx]);
        if (not image)
            continue;
        imageSlot[idx] = static_cast<int>(model.images.size());
        model.images.push_back(std::move(*image));
    }

    // --- Node hierarchy and rest pose ---
    size_t const nodeCount = asset.nodes.size();
    model.parents.assign(nodeCount, -1);
    model.restPose.resize(nodeCount);
    std::vector<std::string> nodeNames;
    for (size_t idx = 0; idx < nodeCount; ++idx)
    {
        auto const &node = asset.nodes[idx];
        nodeNames.emplace_back(node.name);
        for (size_t child : node.children)
            model.parents[child] = static_cast<int>(idx);
        if (auto const *trs = std::get_if<fastgltf::TRS>(&node.transform))
        {
            model.restPose[idx].translation = {
                trs->translation[0], trs->translation[1], trs->translation[2]};
            model.restPose[idx].rotation =
                glm::quat(trs->rotation[3], trs->rotation[0], trs->rotation[1], trs->rotation[2]);
            model.restPose[idx].scale = {trs->scale[0], trs->scale[1], trs->scale[2]};
        }
    }
    // Parents before children: repeatedly add nodes whose parent is already placed.
    std::vector<bool> placed(nodeCount, false);
    while (model.order.size() < nodeCount)
    {
        for (size_t idx = 0; idx < nodeCount; ++idx)
        {
            if (not placed[idx] and
                (model.parents[idx] < 0 or placed[static_cast<size_t>(model.parents[idx])]))
            {
                placed[idx] = true;
                model.order.push_back(static_cast<int>(idx));
            }
        }
    }

    // --- Skins: one palette range per skin ---
    std::vector<uint32_t> skinPaletteBase;
    for (auto const &skin : asset.skins)
    {
        skinPaletteBase.push_back(static_cast<uint32_t>(model.palette.size()));
        std::vector<glm::mat4> inverseBinds(skin.joints.size(), glm::mat4(1.0f));
        if (skin.inverseBindMatrices)
            inverseBinds = readAccessor<glm::mat4>(asset, *skin.inverseBindMatrices);
        for (size_t j = 0; j < skin.joints.size(); ++j)
            model.palette.push_back({static_cast<int>(skin.joints[j]), inverseBinds[j]});
    }

    // --- Meshes ---
    for (size_t nodeIndex = 0; nodeIndex < nodeCount; ++nodeIndex)
    {
        auto const &node = asset.nodes[nodeIndex];
        if (not node.meshIndex)
            continue;

        uint32_t rigidPaletteIndex = std::numeric_limits<uint32_t>::max();
        for (auto const &primitive : asset.meshes[*node.meshIndex].primitives)
        {
            auto positionAttr = primitive.findAttribute("POSITION");
            auto normalAttr = primitive.findAttribute("NORMAL");
            auto jointsAttr = primitive.findAttribute("JOINTS_0");
            auto weightsAttr = primitive.findAttribute("WEIGHTS_0");
            auto uvAttr = primitive.findAttribute("TEXCOORD_0");
            if (positionAttr == primitive.attributes.end())
                continue;

            auto const positions = readAccessor<glm::vec3>(asset, positionAttr->accessorIndex);
            std::vector<glm::vec3> normals(positions.size(), glm::vec3(0, 1, 0));
            if (normalAttr != primitive.attributes.end())
                normals = readAccessor<glm::vec3>(asset, normalAttr->accessorIndex);

            std::vector<glm::vec2> uvs(positions.size(), glm::vec2(0.0f));
            if (uvAttr != primitive.attributes.end())
                uvs = readAccessor<glm::vec2>(asset, uvAttr->accessorIndex);

            // Material: base colour factor and texture; masked and blended parts (hair, lashes)
            // are alpha tested.
            glm::vec4 color(0.8f, 0.8f, 0.8f, 1.0f);
            float texture = 0.0f; // 1 + index in model.images
            float cutoff = 0.0f;
            if (primitive.materialIndex)
            {
                auto const &material = asset.materials[*primitive.materialIndex];
                auto const &factor = material.pbrData.baseColorFactor;
                color = {factor[0], factor[1], factor[2], factor[3]};
                if (auto const &info = material.pbrData.baseColorTexture)
                    if (auto const imageIndex = asset.textures[info->textureIndex].imageIndex)
                        if (imageSlot[*imageIndex] >= 0)
                            texture = static_cast<float>(imageSlot[*imageIndex] + 1);
                if (material.alphaMode == fastgltf::AlphaMode::Mask)
                    cutoff = material.alphaCutoff;
                else if (material.alphaMode == fastgltf::AlphaMode::Blend)
                    cutoff = 0.5f;
            }

            bool const skinned = node.skinIndex and jointsAttr != primitive.attributes.end() and
                weightsAttr != primitive.attributes.end();
            std::vector<glm::uvec4> joints;
            std::vector<glm::vec4> weights;
            if (skinned)
            {
                joints = readAccessor<glm::uvec4>(asset, jointsAttr->accessorIndex);
                weights = readAccessor<glm::vec4>(asset, weightsAttr->accessorIndex);
                uint32_t const base = skinPaletteBase[*node.skinIndex];
                for (auto &j : joints)
                    j += glm::uvec4(base);
            }
            else
            {
                // Rigid part: one joint that follows this node.
                if (rigidPaletteIndex == std::numeric_limits<uint32_t>::max())
                {
                    rigidPaletteIndex = static_cast<uint32_t>(model.palette.size());
                    model.palette.push_back({static_cast<int>(nodeIndex), glm::mat4(1.0f)});
                }
                joints.assign(positions.size(), glm::uvec4(rigidPaletteIndex, 0, 0, 0));
                weights.assign(positions.size(), glm::vec4(1, 0, 0, 0));
            }

            auto const base = static_cast<uint32_t>(model.mesh.skinnedVertices.size());
            for (size_t idx = 0; idx < positions.size(); ++idx)
            {
                model.mesh.skinnedVertices.push_back(
                    {glm::vec4(positions[idx], 1.0f),
                     glm::vec4(normals[idx], 0.0f),
                     color,
                     joints[idx],
                     weights[idx],
                     glm::vec4(uvs[idx], texture, cutoff)});
            }
            if (primitive.indicesAccessor)
                for (uint32_t index : readAccessor<uint32_t>(asset, *primitive.indicesAccessor))
                    model.mesh.indices.push_back(base + index);
            else
                for (uint32_t idx = 0; idx < positions.size(); ++idx)
                    model.mesh.indices.push_back(base + idx);
        }
    }

    // --- Animations ---
    for (auto const &animation : asset.animations)
    {
        AnimationClip clip;
        clip.name = std::string(animation.name);
        for (auto const &channel : animation.channels)
        {
            if (not channel.nodeIndex)
                continue;
            AnimationChannel out;
            out.node = static_cast<int>(*channel.nodeIndex);
            switch (channel.path)
            {
                case fastgltf::AnimationPath::Translation:
                    out.path = AnimationChannel::Path::Translation;
                    break;
                case fastgltf::AnimationPath::Rotation:
                    out.path = AnimationChannel::Path::Rotation;
                    break;
                case fastgltf::AnimationPath::Scale:
                    out.path = AnimationChannel::Path::Scale;
                    break;
                default:
                    continue; // morph target weights are not supported
            }
            auto const &sampler = animation.samplers[channel.samplerIndex];
            out.step = sampler.interpolation == fastgltf::AnimationInterpolation::Step;
            bool const cubic =
                sampler.interpolation == fastgltf::AnimationInterpolation::CubicSpline;
            out.times = readAccessor<float>(asset, sampler.inputAccessor);

            std::vector<glm::vec4> values;
            if (out.path == AnimationChannel::Path::Rotation)
                values = readAccessor<glm::vec4>(asset, sampler.outputAccessor);
            else
                for (glm::vec3 v : readAccessor<glm::vec3>(asset, sampler.outputAccessor))
                    values.emplace_back(v, 0.0f);
            if (cubic)
            { // keep only the values, dropping in/out tangents (approximation)
                for (size_t k = 0; k < out.times.size(); ++k)
                    out.values.push_back(values[k * 3 + 1]);
            }
            else
                out.values = std::move(values);
            if (not out.times.empty())
                clip.duration = std::max(clip.duration, out.times.back());
            clip.channels.push_back(std::move(out));
        }
        model.clips.push_back(std::move(clip));
    }

    model.humanBones = vrmHumanBones(readGltfJson(path));
    if (model.humanBones.empty())
        model.humanBones = humanBonesByName(nodeNames);

    if (model.mesh.skinnedVertices.empty())
        return std::unexpected(std::format("{} contains no meshes", path.filename().string()));
    fitToHeight(model, targetHeight);

    log::info(
        "Loaded {}: {} vertices, {} joints, {} textures, {} humanoid bones, {} clips",
        path.filename().string(),
        model.mesh.skinnedVertices.size(),
        model.palette.size(),
        model.images.size(),
        model.humanBones.size(),
        model.clips.size());
    return model;
}

void fitToHeight(SkinnedModel &model, float targetHeight)
{
    // Measure the model in its first idle frame (the rest pose may be a T-pose).
    Pose pose = model.restPose;
    if (int const idle = model.findClip("Idle"); idle >= 0)
        sampleClip(model.clips[static_cast<size_t>(idle)], 0.0f, pose);
    std::vector<glm::mat4> palette;
    computePalette(model, pose, palette);

    glm::vec3 lo(std::numeric_limits<float>::max());
    glm::vec3 hi(std::numeric_limits<float>::lowest());
    for (gfx::SkinnedVertex const &vertex : model.mesh.skinnedVertices)
    {
        glm::mat4 skin(0.0f);
        for (glm::length_t k = 0; k < 4; ++k) // glm indexes vectors with length_t
            skin += palette[vertex.joints[k]] * vertex.weights[k];
        glm::vec3 const position = skin * vertex.position;
        lo = glm::min(lo, position);
        hi = glm::max(hi, position);
    }

    float const scale = targetHeight / std::max(hi.y - lo.y, 1e-4f);
    glm::vec3 const center = (lo + hi) * 0.5f;
    model.rootFix = glm::scale(glm::mat4(1.0f), glm::vec3(scale)) *
        glm::translate(glm::mat4(1.0f), glm::vec3(-center.x, -lo.y, -center.z));
}

void sampleClip(AnimationClip const &clip, float time, Pose &pose)
{
    for (auto const &channel : clip.channels)
    {
        if (channel.times.empty())
            continue;
        glm::vec4 value;
        if (time <= channel.times.front())
            value = channel.values.front();
        else if (time >= channel.times.back())
            value = channel.values.back();
        else
        {
            auto const next = std::ranges::upper_bound(channel.times, time);
            auto const key = static_cast<size_t>(next - channel.times.begin()) - 1;
            float const t0 = channel.times[key];
            float const t1 = channel.times[key + 1];
            float const t = channel.step ? 0.0f : (time - t0) / (t1 - t0);
            glm::vec4 const a = channel.values[key];
            glm::vec4 const b = channel.values[key + 1];
            if (channel.path == AnimationChannel::Path::Rotation)
            {
                glm::quat const qa(a.w, a.x, a.y, a.z);
                glm::quat const qb(b.w, b.x, b.y, b.z);
                glm::quat const q = glm::slerp(qa, qb, t);
                value = {q.x, q.y, q.z, q.w};
            }
            else
                value = glm::mix(a, b, t);
        }
        NodePose &node = pose[static_cast<size_t>(channel.node)];
        switch (channel.path)
        {
            case AnimationChannel::Path::Translation:
                node.translation = glm::vec3(value);
                break;
            case AnimationChannel::Path::Rotation:
                node.rotation = glm::quat(value.w, value.x, value.y, value.z);
                break;
            case AnimationChannel::Path::Scale:
                node.scale = glm::vec3(value);
                break;
        }
    }
}

void blendPoses(Pose const &a, Pose const &b, float t, Pose &out)
{
    out.resize(a.size());
    for (size_t idx = 0; idx < a.size(); ++idx)
    {
        out[idx].translation = glm::mix(a[idx].translation, b[idx].translation, t);
        out[idx].rotation = glm::slerp(a[idx].rotation, b[idx].rotation, t);
        out[idx].scale = glm::mix(a[idx].scale, b[idx].scale, t);
    }
}

void computePalette(SkinnedModel const &model, Pose const &pose, std::vector<glm::mat4> &out)
{
    std::vector<glm::mat4> global(pose.size());
    for (int node : model.order)
    {
        glm::mat4 const local = localMatrix(pose[static_cast<size_t>(node)]);
        int const parent = model.parents[static_cast<size_t>(node)];
        global[static_cast<size_t>(node)] =
            parent >= 0 ? global[static_cast<size_t>(parent)] * local : local;
    }
    out.resize(model.palette.size());
    for (size_t idx = 0; idx < model.palette.size(); ++idx)
        out[idx] =
            global[static_cast<size_t>(model.palette[idx].node)] * model.palette[idx].inverseBind;
}

} // namespace grphx
