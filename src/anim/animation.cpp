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

namespace grphx {

int SkinnedModel::findClip(std::string_view name) const {
    for (size_t i = 0; i < clips.size(); ++i)
        if (clips[i].name == name)
            return static_cast<int>(i);
    return -1;
}

namespace {

glm::mat4 localMatrix(const NodePose& p) {
    return glm::translate(glm::mat4(1.0f), p.translation) * glm::mat4_cast(p.rotation) *
           glm::scale(glm::mat4(1.0f), p.scale);
}

template <class T>
std::vector<T> readAccessor(const fastgltf::Asset& asset, size_t accessorIndex) {
    const auto& accessor = asset.accessors[accessorIndex];
    std::vector<T> result(accessor.count);
    for (size_t i = 0; i < accessor.count; ++i)
        result[i] = fastgltf::getAccessorElement<T>(asset, accessor, i);
    return result;
}

} // namespace

SkinnedModel loadSkinnedModel(const std::filesystem::path& path, float targetHeight) {
    auto data = fastgltf::GltfDataBuffer::FromPath(path);
    if (data.error() != fastgltf::Error::None)
        fatal(std::format("Cannot read {}", path.string()));

    fastgltf::Parser parser;
    auto loaded = parser.loadGltf(data.get(), path.parent_path(),
                                  fastgltf::Options::LoadExternalBuffers | fastgltf::Options::DecomposeNodeMatrices);
    if (loaded.error() != fastgltf::Error::None)
        fatal(std::format("Cannot parse {}: {}", path.string(), fastgltf::getErrorMessage(loaded.error())));
    const fastgltf::Asset& asset = loaded.get();

    SkinnedModel model;

    // --- Node hierarchy and rest pose ---
    const size_t nodeCount = asset.nodes.size();
    model.parents.assign(nodeCount, -1);
    model.restPose.resize(nodeCount);
    for (size_t i = 0; i < nodeCount; ++i) {
        const auto& node = asset.nodes[i];
        for (size_t child : node.children)
            model.parents[child] = static_cast<int>(i);
        if (const auto* trs = std::get_if<fastgltf::TRS>(&node.transform)) {
            model.restPose[i].translation = {trs->translation[0], trs->translation[1], trs->translation[2]};
            model.restPose[i].rotation = glm::quat(trs->rotation[3], trs->rotation[0], trs->rotation[1], trs->rotation[2]);
            model.restPose[i].scale = {trs->scale[0], trs->scale[1], trs->scale[2]};
        }
    }
    // Parents before children: repeatedly add nodes whose parent is already placed.
    std::vector<bool> placed(nodeCount, false);
    while (model.order.size() < nodeCount) {
        for (size_t i = 0; i < nodeCount; ++i) {
            if (!placed[i] && (model.parents[i] < 0 || placed[static_cast<size_t>(model.parents[i])])) {
                placed[i] = true;
                model.order.push_back(static_cast<int>(i));
            }
        }
    }

    // --- Skins: one palette range per skin ---
    std::vector<uint32_t> skinPaletteBase;
    for (const auto& skin : asset.skins) {
        skinPaletteBase.push_back(static_cast<uint32_t>(model.palette.size()));
        std::vector<glm::mat4> inverseBinds(skin.joints.size(), glm::mat4(1.0f));
        if (skin.inverseBindMatrices)
            inverseBinds = readAccessor<glm::mat4>(asset, *skin.inverseBindMatrices);
        for (size_t j = 0; j < skin.joints.size(); ++j)
            model.palette.push_back({static_cast<int>(skin.joints[j]), inverseBinds[j]});
    }

    // --- Meshes ---
    for (size_t nodeIndex = 0; nodeIndex < nodeCount; ++nodeIndex) {
        const auto& node = asset.nodes[nodeIndex];
        if (!node.meshIndex)
            continue;

        uint32_t rigidPaletteIndex = std::numeric_limits<uint32_t>::max();
        for (const auto& primitive : asset.meshes[*node.meshIndex].primitives) {
            auto positionAttr = primitive.findAttribute("POSITION");
            auto normalAttr = primitive.findAttribute("NORMAL");
            auto jointsAttr = primitive.findAttribute("JOINTS_0");
            auto weightsAttr = primitive.findAttribute("WEIGHTS_0");
            if (positionAttr == primitive.attributes.end())
                continue;

            const auto positions = readAccessor<glm::vec3>(asset, positionAttr->accessorIndex);
            std::vector<glm::vec3> normals(positions.size(), glm::vec3(0, 1, 0));
            if (normalAttr != primitive.attributes.end())
                normals = readAccessor<glm::vec3>(asset, normalAttr->accessorIndex);

            glm::vec4 color(0.8f, 0.8f, 0.8f, 1.0f);
            if (primitive.materialIndex) {
                const auto& factor = asset.materials[*primitive.materialIndex].pbrData.baseColorFactor;
                color = {factor[0], factor[1], factor[2], factor[3]};
            }

            const bool skinned = node.skinIndex && jointsAttr != primitive.attributes.end() &&
                                 weightsAttr != primitive.attributes.end();
            std::vector<glm::uvec4> joints;
            std::vector<glm::vec4> weights;
            if (skinned) {
                joints = readAccessor<glm::uvec4>(asset, jointsAttr->accessorIndex);
                weights = readAccessor<glm::vec4>(asset, weightsAttr->accessorIndex);
                const uint32_t base = skinPaletteBase[*node.skinIndex];
                for (auto& j : joints)
                    j += glm::uvec4(base);
            } else {
                // Rigid part: one joint that follows this node.
                if (rigidPaletteIndex == std::numeric_limits<uint32_t>::max()) {
                    rigidPaletteIndex = static_cast<uint32_t>(model.palette.size());
                    model.palette.push_back({static_cast<int>(nodeIndex), glm::mat4(1.0f)});
                }
                joints.assign(positions.size(), glm::uvec4(rigidPaletteIndex, 0, 0, 0));
                weights.assign(positions.size(), glm::vec4(1, 0, 0, 0));
            }

            const auto base = static_cast<uint32_t>(model.mesh.skinnedVertices.size());
            for (size_t i = 0; i < positions.size(); ++i) {
                model.mesh.skinnedVertices.push_back({glm::vec4(positions[i], 1.0f), glm::vec4(normals[i], 0.0f), color,
                                                      joints[i], weights[i]});
            }
            if (primitive.indicesAccessor) {
                for (uint32_t index : readAccessor<uint32_t>(asset, *primitive.indicesAccessor))
                    model.mesh.indices.push_back(base + index);
            } else {
                for (uint32_t i = 0; i < positions.size(); ++i)
                    model.mesh.indices.push_back(base + i);
            }
        }
    }

    // --- Animations ---
    for (const auto& animation : asset.animations) {
        AnimationClip clip;
        clip.name = std::string(animation.name);
        for (const auto& channel : animation.channels) {
            if (!channel.nodeIndex)
                continue;
            AnimationChannel out;
            out.node = static_cast<int>(*channel.nodeIndex);
            switch (channel.path) {
            case fastgltf::AnimationPath::Translation: out.path = AnimationChannel::Path::Translation; break;
            case fastgltf::AnimationPath::Rotation: out.path = AnimationChannel::Path::Rotation; break;
            case fastgltf::AnimationPath::Scale: out.path = AnimationChannel::Path::Scale; break;
            default: continue; // morph target weights are not supported
            }
            const auto& sampler = animation.samplers[channel.samplerIndex];
            out.step = sampler.interpolation == fastgltf::AnimationInterpolation::Step;
            const bool cubic = sampler.interpolation == fastgltf::AnimationInterpolation::CubicSpline;
            out.times = readAccessor<float>(asset, sampler.inputAccessor);

            std::vector<glm::vec4> values;
            if (out.path == AnimationChannel::Path::Rotation) {
                values = readAccessor<glm::vec4>(asset, sampler.outputAccessor);
            } else {
                for (glm::vec3 v : readAccessor<glm::vec3>(asset, sampler.outputAccessor))
                    values.emplace_back(v, 0.0f);
            }
            if (cubic) { // keep only the values, dropping in/out tangents (approximation)
                for (size_t k = 0; k < out.times.size(); ++k)
                    out.values.push_back(values[k * 3 + 1]);
            } else {
                out.values = std::move(values);
            }
            if (!out.times.empty())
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
    glm::vec3 lo(std::numeric_limits<float>::max()), hi(std::numeric_limits<float>::lowest());
    for (const auto& v : model.mesh.skinnedVertices) {
        glm::mat4 skin(0.0f);
        for (int k = 0; k < 4; ++k)
            skin += palette[v.joints[k]] * v.weights[k];
        const glm::vec3 p = skin * v.position;
        lo = glm::min(lo, p);
        hi = glm::max(hi, p);
    }
    const float scale = targetHeight / std::max(hi.y - lo.y, 1e-4f);
    const glm::vec3 center = (lo + hi) * 0.5f;
    model.rootFix = glm::scale(glm::mat4(1.0f), glm::vec3(scale)) *
                    glm::translate(glm::mat4(1.0f), glm::vec3(-center.x, -lo.y, -center.z));

    log::info("  bounds ({:.3f}, {:.3f}, {:.3f}) - ({:.3f}, {:.3f}, {:.3f}), scale {:.4f}", lo.x, lo.y, lo.z, hi.x, hi.y,
              hi.z, scale);
    log::info("Loaded {}: {} vertices, {} joints, {} clips", path.filename().string(),
              model.mesh.skinnedVertices.size(), model.palette.size(), model.clips.size());
    return model;
}

void sampleClip(const AnimationClip& clip, float time, Pose& pose) {
    for (const auto& channel : clip.channels) {
        if (channel.times.empty())
            continue;
        glm::vec4 value;
        if (time <= channel.times.front()) {
            value = channel.values.front();
        } else if (time >= channel.times.back()) {
            value = channel.values.back();
        } else {
            const auto next = std::upper_bound(channel.times.begin(), channel.times.end(), time);
            const auto i = static_cast<size_t>(next - channel.times.begin()) - 1;
            const float t0 = channel.times[i], t1 = channel.times[i + 1];
            const float t = channel.step ? 0.0f : (time - t0) / (t1 - t0);
            const glm::vec4 a = channel.values[i], b = channel.values[i + 1];
            if (channel.path == AnimationChannel::Path::Rotation) {
                const glm::quat qa(a.w, a.x, a.y, a.z), qb(b.w, b.x, b.y, b.z);
                const glm::quat q = glm::slerp(qa, qb, t);
                value = {q.x, q.y, q.z, q.w};
            } else {
                value = glm::mix(a, b, t);
            }
        }
        NodePose& node = pose[static_cast<size_t>(channel.node)];
        switch (channel.path) {
        case AnimationChannel::Path::Translation: node.translation = glm::vec3(value); break;
        case AnimationChannel::Path::Rotation: node.rotation = glm::quat(value.w, value.x, value.y, value.z); break;
        case AnimationChannel::Path::Scale: node.scale = glm::vec3(value); break;
        }
    }
}

void blendPoses(const Pose& a, const Pose& b, float t, Pose& out) {
    out.resize(a.size());
    for (size_t i = 0; i < a.size(); ++i) {
        out[i].translation = glm::mix(a[i].translation, b[i].translation, t);
        out[i].rotation = glm::slerp(a[i].rotation, b[i].rotation, t);
        out[i].scale = glm::mix(a[i].scale, b[i].scale, t);
    }
}

void computePalette(const SkinnedModel& model, const Pose& pose, std::vector<glm::mat4>& out) {
    std::vector<glm::mat4> global(pose.size());
    for (int node : model.order) {
        const glm::mat4 local = localMatrix(pose[static_cast<size_t>(node)]);
        const int parent = model.parents[static_cast<size_t>(node)];
        global[static_cast<size_t>(node)] = parent >= 0 ? global[static_cast<size_t>(parent)] * local : local;
    }
    out.resize(model.palette.size());
    for (size_t i = 0; i < model.palette.size(); ++i)
        out[i] = global[static_cast<size_t>(model.palette[i].node)] * model.palette[i].inverseBind;
}

} // namespace grphx
