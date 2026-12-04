#include "anim/animation.hpp"

#include "anim/body_colliders.hpp"
#include "anim/garment_layers.hpp"
#include "anim/spring_bones.hpp"
#include "core/log.hpp"
#include "gfx/texture_compression.hpp"

#include <fastgltf/core.hpp>
#include <fastgltf/glm_element_traits.hpp>
#include <fastgltf/tools.hpp>
#include <fastgltf/types.hpp>
#include <glm/gtc/matrix_transform.hpp>

#include <stb_image.h>

#include <algorithm>
#include <cctype>
#include <cstring>
#include <limits>
#include <span>
#include <utility>

namespace grphx
{

int SkinnedModel::findClip(std::string_view name) const
{
    for (size_t idx = 0; idx < clips.size(); ++idx)
        if (clips[idx].name == name)
            return static_cast<int>(idx);
    return -1;
}

glm::mat4 nodeMatrix(NodePose const &p)
{
    return glm::translate(glm::mat4(1.0f), p.translation) * glm::mat4_cast(p.rotation) *
        glm::scale(glm::mat4(1.0f), p.scale);
}

namespace
{

template <class T> std::vector<T> readAccessor(fastgltf::Asset const &asset, size_t accessorIndex)
{
    auto const &accessor = asset.accessors[accessorIndex];
    std::vector<T> result(accessor.count);
    for (size_t idx = 0; idx < accessor.count; ++idx)
        result[idx] = fastgltf::getAccessorElement<T>(asset, accessor, idx);
    return result;
}

// The encoded file (PNG, JPEG) of an image embedded in (or loaded alongside) the glTF file.
std::span<std::byte const> imageFile(fastgltf::Asset const &asset, fastgltf::Image const &image)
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
    return bytes;
}

std::optional<gfx::ImageData> decodeImage(std::span<std::byte const> bytes)
{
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
        .width = static_cast<uint32_t>(width),
        .height = static_cast<uint32_t>(height),
        .rgba = std::vector<uint8_t>(pixels, pixels + static_cast<size_t>(width) * height * 4)};
    stbi_image_free(pixels);
    return result;
}

std::optional<gfx::ImageData> loadImage(std::span<std::byte const> file, bool compress)
{
    if (not compress)
        return decodeImage(file);
    if (file.empty())
        return std::nullopt;
    return gfx::compressedTexture(file, [file] { return decodeImage(file); });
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
        {"spine", {"spine", "cspine", "spine01"}},
        {"leftShoulder", {"leftshoulder", "lshoulder", "claviclel", "shoulderl"}},
        {"rightShoulder", {"rightshoulder", "rshoulder", "clavicler", "shoulderr"}},
        {"head", {"head", "chead"}},
        {"leftUpperArm", {"leftupperarm", "leftarm", "lupperarm", "upperarml"}},
        {"leftLowerArm", {"leftlowerarm", "leftforearm", "llowerarm", "forearml", "lowerarml"}},
        {"leftHand", {"lefthand", "lhand", "handl"}},
        {"rightUpperArm", {"rightupperarm", "rightarm", "rupperarm", "upperarmr"}},
        {"rightLowerArm", {"rightlowerarm", "rightforearm", "rlowerarm", "forearmr", "lowerarmr"}},
        {"rightHand", {"righthand", "rhand", "handr"}},
        {"leftUpperLeg", {"leftupperleg", "leftupleg", "lupperleg", "thighl", "upperlegl"}},
        {"leftLowerLeg", {"leftlowerleg", "leftleg", "llowerleg", "shinl", "calfl", "lowerlegl"}},
        {"leftFoot", {"leftfoot", "lfoot", "footl"}},
        {"rightUpperLeg", {"rightupperleg", "rightupleg", "rupperleg", "thighr", "upperlegr"}},
        {"rightLowerLeg",
         {"rightlowerleg", "rightleg", "rlowerleg", "shinr", "calfr", "lowerlegr"}},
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

// Use the rest skeleton to taper secondary deformation away from the knees and waist.
void configureLegTissue(SkinnedModel &model, std::span<std::string const> names)
{
    if (not model.humanBones.contains("hips") or not model.humanBones.contains("leftUpperLeg") or
        not model.humanBones.contains("rightUpperLeg") or
        not model.humanBones.contains("leftLowerLeg") or
        not model.humanBones.contains("rightLowerLeg"))
        return;
    std::vector<glm::mat4> rest;
    std::vector<glm::mat4> palette;
    computeNodeTransforms(model, model.restPose, rest);
    computePalette(model, model.restPose, palette);
    int const hips = model.humanBones.at("hips");
    int const left = model.humanBones.at("leftUpperLeg");
    int const right = model.humanBones.at("rightUpperLeg");
    glm::vec3 const leftHip(rest[static_cast<size_t>(left)][3]);
    glm::vec3 const rightHip(rest[static_cast<size_t>(right)][3]);
    glm::vec3 const middle = (leftHip + rightHip) * 0.5f;
    glm::vec3 const down =
        glm::vec3(rest[static_cast<size_t>(model.humanBones.at("leftLowerLeg"))][3]) - leftHip;
    float const length = glm::length(down);
    if (length < 1e-5f or glm::length(leftHip - rightHip) < 1e-5f)
        return;
    glm::vec3 const lateral = glm::normalize(leftHip - rightHip);
    glm::vec3 const rear = glm::cross(lateral, down / length);
    for (gfx::SkinnedVertex &vertex : model.mesh.skinnedVertices)
    {
        glm::vec4 point(0.0f);
        float leg = 0.0f;
        float pelvis = 0.0f;
        for (glm::length_t idx = 0; idx < 4; ++idx)
        {
            uint32_t const joint = vertex.joints[idx];
            int const node = model.palette[joint].node;
            float const weight = vertex.weights[idx];
            point += palette[joint] * vertex.position * weight;
            if (node == hips)
                pelvis += weight;
            if (node == left or node == right or
                names[static_cast<size_t>(node)] == "J_Sec_L_UpperLeg" or
                names[static_cast<size_t>(node)] == "J_Sec_R_UpperLeg")
                leg += weight;
        }
        glm::vec3 const offset = (glm::vec3(point) - middle) / length;
        float const height = glm::dot(offset, down / length);
        float const mask = glm::smoothstep(-0.3f, 0.0f, height) *
            (1.0f - glm::smoothstep(0.45f, 0.94f, height)) *
            (leg + pelvis * glm::smoothstep(0.0f, 0.2f, glm::dot(offset, rear)));
        float const side = glm::smoothstep(-0.12f, 0.12f, glm::dot(offset, lateral));
        vertex.blinkPosition.w = mask * side;
        vertex.relaxedPosition.w = mask * (1.0f - side);
    }
}

// The vertex offset an expression's morph targets are baked into.
glm::vec4 &expressionOffset(gfx::SkinnedVertex &vertex, Expression expression)
{
    switch (expression)
    {
        case Expression::Relaxed:
            return vertex.relaxedPosition;
        case Expression::Mouth:
            return vertex.mouthPosition;
        case Expression::Blink:
            break;
    }
    return vertex.blinkPosition;
}

std::expected<SkinnedModel, std::string>
loadRig(std::filesystem::path const &path, std::optional<float> targetHeight, bool compressTextures)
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
        std::optional<gfx::ImageData> image =
            loadImage(imageFile(asset, asset.images[idx]), compressTextures);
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
    std::vector<int> firstChildren(nodeCount, -1);
    for (size_t idx = 0; idx < nodeCount; ++idx)
    {
        auto const &node = asset.nodes[idx];
        nodeNames.emplace_back(node.name);
        if (not node.children.empty())
            firstChildren[idx] = static_cast<int>(node.children.front());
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

    std::vector<ExpressionBind> const expressionBinds =
        loadVrmRig(model, path, nodeNames, firstChildren);
    if (model.humanBones.empty())
        model.humanBones = humanBonesByName(nodeNames);

    // --- Skins: one palette range per skin ---
    std::vector<std::vector<uint32_t>> skinJoints;
    std::vector<std::vector<uint32_t>> entriesByNode(nodeCount);
    for (auto const &skin : asset.skins)
    {
        std::vector<uint32_t> &remap = skinJoints.emplace_back();
        std::vector<glm::mat4> inverseBinds(skin.joints.size(), glm::mat4(1.0f));
        if (skin.inverseBindMatrices)
            inverseBinds = readAccessor<glm::mat4>(asset, *skin.inverseBindMatrices);
        for (size_t idx = 0; idx < skin.joints.size(); ++idx)
        {
            size_t const node = skin.joints[idx];
            std::vector<uint32_t> &entries = entriesByNode[node];
            auto const match = std::ranges::find_if(
                entries,
                [&](uint32_t slot)
                { return model.palette[slot].inverseBind == inverseBinds[idx]; });
            if (match != entries.end())
                remap.push_back(*match);
            else
            {
                remap.push_back(static_cast<uint32_t>(model.palette.size()));
                entries.push_back(remap.back());
                model.palette.push_back({static_cast<int>(node), inverseBinds[idx]});
            }
        }
    }

    // --- Meshes ---
    std::vector<PrimitiveRange> primitiveRanges;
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
                std::vector<uint32_t> const &remap = skinJoints[*node.skinIndex];
                for (auto &j : joints)
                    for (glm::length_t component = 0; component < 4; ++component)
                    {
                        if (j[component] >= remap.size())
                            return std::unexpected("Vertex references a joint outside its skin");
                        j[component] = remap[j[component]];
                    }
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
            primitiveRanges.push_back(
                {.node = nodeIndex,
                 .first = base,
                 .count = static_cast<uint32_t>(positions.size())});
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
            for (ExpressionBind const &bind : expressionBinds)
            {
                if (bind.target >= primitive.targets.size() or
                    (not std::cmp_equal(bind.node, nodeIndex) and
                     not std::cmp_equal(bind.mesh, *node.meshIndex)))
                    continue;
                auto const &target = primitive.targets[bind.target];
                auto const positionDelta = primitive.findTargetAttribute(bind.target, "POSITION");
                auto const normalDelta = primitive.findTargetAttribute(bind.target, "NORMAL");
                if (positionDelta != target.end() and
                    asset.accessors[positionDelta->accessorIndex].count == positions.size())
                    for (size_t idx = 0; idx < positions.size(); ++idx)
                        expressionOffset(model.mesh.skinnedVertices[base + idx], bind.expression) +=
                            glm::vec4(
                                fastgltf::getAccessorElement<glm::vec3>(
                                    asset, asset.accessors[positionDelta->accessorIndex], idx) *
                                    bind.weight,
                                0.0f);
                // Only the blink bends normals: closed eyelids face a new way, a smile or an open
                // mouth hardly does.
                if (bind.expression == Expression::Blink and normalDelta != target.end() and
                    asset.accessors[normalDelta->accessorIndex].count == positions.size())
                    for (size_t idx = 0; idx < positions.size(); ++idx)
                        model.mesh.skinnedVertices[base + idx].blinkNormal += glm::vec4(
                            fastgltf::getAccessorElement<glm::vec3>(
                                asset, asset.accessors[normalDelta->accessorIndex], idx) *
                                bind.weight,
                            0.0f);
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

    if (not targetHeight)
        return model;
    if (model.mesh.skinnedVertices.empty())
        return std::unexpected(std::format("{} contains no meshes", path.filename().string()));
    fitToHeight(model, *targetHeight);
    followOuterLayers(model, primitiveRanges);
    configureLegTissue(model, nodeNames);
    fitHairColliders(model);
    measureRestClearance(model);

    log::info(
        "Loaded {}: {} vertices, {} joints, {} textures, {} humanoid bones, {} clips",
        path.filename().string(),
        model.mesh.skinnedVertices.size(),
        model.palette.size(),
        model.images.size(),
        model.humanBones.size(),
        model.clips.size());
    if (not model.vrm.springs.empty() or not expressionBinds.empty())
        log::info(
            "  VRM: {} spring chains, {} colliders, {} expression binds",
            model.vrm.springs.size(),
            model.vrm.colliders.size(),
            expressionBinds.size());
    return model;
}

} // namespace

std::expected<SkinnedModel, std::string>
loadSkinnedModel(std::filesystem::path const &path, float targetHeight, bool compressTextures)
{
    return loadRig(path, targetHeight, compressTextures);
}

std::expected<SkinnedModel, std::string> loadMotionRig(std::filesystem::path const &path)
{
    return loadRig(path, std::nullopt, false);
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

void computeNodeTransforms(SkinnedModel const &model, Pose const &pose, std::vector<glm::mat4> &out)
{
    out.resize(pose.size());
    for (int const node : model.order)
    {
        auto const idx = static_cast<size_t>(node);
        glm::mat4 const local = nodeMatrix(pose[idx]);
        int const parent = model.parents[idx];
        out[idx] = parent >= 0 ? out[static_cast<size_t>(parent)] * local : local;
    }
}

void computePalette(SkinnedModel const &model, Pose const &pose, std::vector<glm::mat4> &out)
{
    std::vector<glm::mat4> global;
    computeNodeTransforms(model, pose, global);
    out.resize(model.palette.size());
    for (size_t idx = 0; idx < model.palette.size(); ++idx)
        out[idx] =
            global[static_cast<size_t>(model.palette[idx].node)] * model.palette[idx].inverseBind;
}

} // namespace grphx
