#include "anim/animation.hpp"

#include "core/log.hpp"

#include <fastgltf/core.hpp>
#include <fastgltf/glm_element_traits.hpp>
#include <fastgltf/tools.hpp>
#include <fastgltf/types.hpp>
#include <glm/gtc/matrix_transform.hpp>

#include <algorithm>
#include <cstring>
#include <limits>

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

} // namespace

SkinnedModel loadSkinnedModel(std::filesystem::path const &path, float targetHeight)
{
    auto data = fastgltf::GltfDataBuffer::FromPath(path);
    if (data.error() != fastgltf::Error::None)
        fatal(std::format("Cannot read {}", path.string()));

    fastgltf::Parser parser;
    auto loaded = parser.loadGltf(
        data.get(),
        path.parent_path(),
        fastgltf::Options::LoadExternalBuffers | fastgltf::Options::DecomposeNodeMatrices);
    if (loaded.error() != fastgltf::Error::None)
        fatal(
            std::format(
                "Cannot parse {}: {}", path.string(), fastgltf::getErrorMessage(loaded.error())));
    fastgltf::Asset const &asset = loaded.get();

    SkinnedModel model;

    // --- Node hierarchy and rest pose ---
    size_t const nodeCount = asset.nodes.size();
    model.parents.assign(nodeCount, -1);
    model.restPose.resize(nodeCount);
    for (size_t idx = 0; idx < nodeCount; ++idx)
    {
        auto const &node = asset.nodes[idx];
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
            if (positionAttr == primitive.attributes.end())
                continue;

            auto const positions = readAccessor<glm::vec3>(asset, positionAttr->accessorIndex);
            std::vector<glm::vec3> normals(positions.size(), glm::vec3(0, 1, 0));
            if (normalAttr != primitive.attributes.end())
                normals = readAccessor<glm::vec3>(asset, normalAttr->accessorIndex);

            glm::vec4 color(0.8f, 0.8f, 0.8f, 1.0f);
            if (primitive.materialIndex)
            {
                auto const &factor =
                    asset.materials[*primitive.materialIndex].pbrData.baseColorFactor;
                color = {factor[0], factor[1], factor[2], factor[3]};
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
                     weights[idx]});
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

    // --- Normalize size: measure the model in its first idle frame ---
    Pose pose = model.restPose;
    if (int idle = model.findClip("Idle"); idle >= 0)
        sampleClip(model.clips[static_cast<size_t>(idle)], 0.0f, pose);
    std::vector<glm::mat4> palette;
    computePalette(model, pose, palette);
    glm::vec3 lo(std::numeric_limits<float>::max());
    glm::vec3 hi(std::numeric_limits<float>::lowest());
    for (auto const &v : model.mesh.skinnedVertices)
    {
        glm::mat4 skin(0.0f);
        for (glm::length_t k = 0; k < 4; ++k) // glm indexes vectors with length_t
            skin += palette[v.joints[k]] * v.weights[k];
        glm::vec3 const p = skin * v.position;
        lo = glm::min(lo, p);
        hi = glm::max(hi, p);
    }
    float const scale = targetHeight / std::max(hi.y - lo.y, 1e-4f);
    glm::vec3 const center = (lo + hi) * 0.5f;
    model.rootFix = glm::scale(glm::mat4(1.0f), glm::vec3(scale)) *
        glm::translate(glm::mat4(1.0f), glm::vec3(-center.x, -lo.y, -center.z));

    log::info(
        "  bounds ({:.3f}, {:.3f}, {:.3f}) - ({:.3f}, {:.3f}, {:.3f}), scale {:.4f}",
        lo.x,
        lo.y,
        lo.z,
        hi.x,
        hi.y,
        hi.z,
        scale);
    log::info(
        "Loaded {}: {} vertices, {} joints, {} clips",
        path.filename().string(),
        model.mesh.skinnedVertices.size(),
        model.palette.size(),
        model.clips.size());
    return model;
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
