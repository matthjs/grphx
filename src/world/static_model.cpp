#include "world/static_model.hpp"

#include "core/parallel.hpp"
#include "gfx/renderer.hpp"
#include "gfx/texture_compression.hpp"

#include <fastgltf/core.hpp>
#include <fastgltf/glm_element_traits.hpp>
#include <fastgltf/tools.hpp>
#include <fastgltf/types.hpp>
#include <meshoptimizer.h>
#include <stb_image.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <format>
#include <fstream>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <span>
#include <utility>

namespace grphx
{

namespace
{

// glTF emission is relative (0..1, times KHR_materials_emissive_strength); the renderer's is in
// cd/m^2. This makes an emission of 1 glow like a lamp at dusk.
constexpr float kEmissionScale = 1000.0f;

// One image as a texture: colour (sRGB) or data (linear), and for cut-out foliage its colour
// with the separate alpha map merged in.
struct TextureKey
{
    size_t image;
    bool   linear;
    bool   alpha;

    auto operator<=>(TextureKey const &) const = default;
};

// A glTF material as the renderer has it, with what the loader needs per vertex.
struct MaterialInfo
{
    uint32_t  index = 0;                           // Renderer::addMaterial
    bool      masked = false;                      // cut out by alpha (foliage)
    glm::vec4 uvTransform{1.0f, 1.0f, 0.0f, 0.0f}; // KHR_texture_transform: scale xy, offset zw
};

// Poly Haven keeps foliage alpha in its own map beside the colour: "x_diff_1k.jpg" goes with
// "x_alpha_1k.jpg" (fetched by tools/fetch_assets.py).
std::optional<std::filesystem::path>
alphaFileOf(fastgltf::Image const &image, std::filesystem::path const &folder)
{
    auto const *uri = std::get_if<fastgltf::sources::URI>(&image.data);
    if (uri == nullptr)
        return std::nullopt;
    std::string name = uri->uri->fspath().string();
    size_t const at = name.rfind("_diff_");
    if (at == std::string::npos)
        return std::nullopt;
    name.replace(at, 6, "_alpha_");
    std::filesystem::path path = folder / name;
    if (not std::filesystem::exists(path))
        return std::nullopt;
    return path;
}

// Copies a greyscale alpha map into the image's alpha channel (same size only).
void mergeAlpha(gfx::ImageData &image, std::filesystem::path const &file)
{
    int width = 0;
    int height = 0;
    int channels = 0;
    stbi_uc *alpha = stbi_load(file.string().c_str(), &width, &height, &channels, 1);
    if (alpha == nullptr)
        return;
    if (std::cmp_equal(width, image.width) and std::cmp_equal(height, image.height))
        for (size_t idx = 0; idx != static_cast<size_t>(width) * height; ++idx)
            image.rgba[idx * 4 + 3] = alpha[idx];
    stbi_image_free(alpha);
}

// The image's encoded bytes, or its file next to the glTF file.
std::optional<gfx::ImageData> decodeImage(
    fastgltf::Asset const &asset, fastgltf::Image const &image, std::filesystem::path const &folder)
{
    int width = 0;
    int height = 0;
    int channels = 0;
    stbi_uc *pixels = nullptr;
    std::visit(
        fastgltf::visitor{
            [&](fastgltf::sources::URI const &uri)
            {
                std::string const path = (folder / uri.uri->fspath()).string();
                pixels = stbi_load(path.c_str(), &width, &height, &channels, 4);
            },
            [&](fastgltf::sources::BufferView const &view)
            {
                std::span<std::byte const> const bytes =
                    fastgltf::DefaultBufferDataAdapter{}(asset, view.bufferViewIndex);
                pixels = stbi_load_from_memory(
                    reinterpret_cast<stbi_uc const *>(bytes.data()),
                    static_cast<int>(bytes.size()),
                    &width,
                    &height,
                    &channels,
                    4);
            },
            [](auto const &) {}},
        image.data);
    if (pixels == nullptr)
        return std::nullopt;
    gfx::ImageData result{
        .width = static_cast<uint32_t>(width),
        .height = static_cast<uint32_t>(height),
        .rgba = std::vector<uint8_t>(pixels, pixels + static_cast<size_t>(width) * height * 4)};
    stbi_image_free(pixels);
    return result;
}

// Whether a metallic-roughness texture is a packed ambient occlusion / roughness / metallic map
// (Poly Haven's "_arm" files): its red channel is then the occlusion glTF leaves out.
bool packsOcclusion(fastgltf::Image const &image)
{
    auto const *uri = std::get_if<fastgltf::sources::URI>(&image.data);
    return uri != nullptr and
        uri->uri->fspath().filename().string().find("_arm") != std::string::npos;
}

std::optional<size_t> imageOf(fastgltf::Asset const &asset, size_t textureIndex)
{
    return asset.textures[textureIndex].imageIndex;
}

// Tangents along +u for normal mapping, from each triangle's uv gradients (Lengyel's method),
// averaged per vertex and made orthogonal to the normal. w is the bitangent's handedness. glTF
// normal maps point +y up the image, towards decreasing v: the bitangent follows -v.
void computeTangents(gfx::MeshData &mesh, size_t firstVertex, size_t firstIndex)
{
    size_t const count = mesh.vertices.size() - firstVertex;
    std::vector<glm::vec3> tangents(count, glm::vec3(0.0f));
    std::vector<glm::vec3> bitangents(count, glm::vec3(0.0f));
    for (size_t idx = firstIndex; idx + 2 < mesh.indices.size(); idx += 3)
    {
        std::array<uint32_t, 3> const corner{
            mesh.indices[idx], mesh.indices[idx + 1], mesh.indices[idx + 2]};
        glm::vec3 const p0(mesh.vertices[corner[0]].position);
        glm::vec3 const e1 = glm::vec3(mesh.vertices[corner[1]].position) - p0;
        glm::vec3 const e2 = glm::vec3(mesh.vertices[corner[2]].position) - p0;
        glm::vec2 const uv0(mesh.textured[corner[0]].texcoord);
        glm::vec2 const d1 = glm::vec2(mesh.textured[corner[1]].texcoord) - uv0;
        glm::vec2 const d2 = glm::vec2(mesh.textured[corner[2]].texcoord) - uv0;
        float const determinant = d1.x * d2.y - d2.x * d1.y;
        if (std::abs(determinant) < 1e-12f)
            continue;
        float const inverse = 1.0f / determinant;
        glm::vec3 const tangent = (e1 * d2.y - e2 * d1.y) * inverse;
        glm::vec3 const bitangent = (e1 * d2.x - e2 * d1.x) * inverse;
        for (uint32_t const vertex : corner)
        {
            tangents[vertex - firstVertex] += tangent;
            bitangents[vertex - firstVertex] += bitangent;
        }
    }
    for (size_t idx = 0; idx != count; ++idx)
    {
        glm::vec3 const n(mesh.vertices[firstVertex + idx].normal);
        glm::vec3 t = tangents[idx] - n * glm::dot(n, tangents[idx]);
        if (glm::dot(t, t) < 1e-20f) // no uv gradient: any direction across the normal
            t = glm::cross(n, std::abs(n.y) < 0.99f ? glm::vec3(0, 1, 0) : glm::vec3(1, 0, 0));
        t = glm::normalize(t);
        float const sign = glm::dot(glm::cross(n, t), bitangents[idx]) < 0.0f ? -1.0f : 1.0f;
        mesh.textured[firstVertex + idx].tangent = glm::vec4(t, sign);
    }
}

// Every texture the materials use, decoded in parallel and uploaded.
std::map<TextureKey, uint32_t> uploadTextures(
    fastgltf::Asset const &asset, std::filesystem::path const &folder, gfx::Renderer &renderer)
{
    std::map<TextureKey, uint32_t> slots;
    auto const want = [&](auto const &info, bool linear, bool alpha)
    {
        if (not info)
            return;
        if (std::optional<size_t> const image = imageOf(asset, info->textureIndex))
            slots.emplace(TextureKey{*image, linear, alpha}, gfx::TexturedMaterial::kNoTexture);
    };
    for (fastgltf::Material const &material : asset.materials)
    {
        bool const masked = material.alphaMode != fastgltf::AlphaMode::Opaque;
        want(material.pbrData.baseColorTexture, false, masked);
        want(material.pbrData.metallicRoughnessTexture, true, false);
        want(material.normalTexture, true, false);
        want(material.occlusionTexture, true, false);
        want(material.emissiveTexture, false, false);
    }
    if (slots.empty()) // parallelFor needs at least one item
        return slots;
    std::vector<TextureKey> keys;
    keys.reserve(slots.size());
    for (auto const &[key, slot] : slots)
        keys.push_back(key);
    std::vector<std::optional<gfx::ImageData>> images(keys.size());
    parallelFor(
        keys.size(),
        [&](size_t begin, size_t end)
        {
            for (size_t idx = begin; idx != end; ++idx)
            {
                fastgltf::Image const &source = asset.images[keys[idx].image];
                images[idx] = decodeImage(asset, source, folder);
                if (not images[idx] or not keys[idx].alpha)
                    continue;
                if (std::optional<std::filesystem::path> const alpha = alphaFileOf(source, folder))
                    mergeAlpha(*images[idx], *alpha);
            }
        });
    for (size_t idx = 0; idx != keys.size(); ++idx)
    {
        std::optional<gfx::ImageData> &image = images[idx];
        if (not image)
            continue;
        image->linear = keys[idx].linear;
        slots[keys[idx]] = renderer.uploadTexture(*image);
    }
    return slots;
}

// The glTF materials as renderer materials (the last one is a plain white material for
// primitives without one).
std::vector<MaterialInfo> addMaterials(
    fastgltf::Asset const &asset,
    std::map<TextureKey, uint32_t> const &slots,
    gfx::Renderer &renderer)
{
    auto const slot = [&](auto const &info, bool linear, bool alpha = false)
    {
        if (not info)
            return gfx::TexturedMaterial::kNoTexture;
        std::optional<size_t> const image = imageOf(asset, info->textureIndex);
        auto const found = image ? slots.find({*image, linear, alpha}) : slots.end();
        return found == slots.end() ? gfx::TexturedMaterial::kNoTexture : found->second;
    };
    std::vector<MaterialInfo> result;
    for (fastgltf::Material const &material : asset.materials)
    {
        gfx::TexturedMaterial out;
        MaterialInfo info;
        // Blended foliage is drawn cut out too: sorting it would cost far more than it shows.
        info.masked = material.alphaMode != fastgltf::AlphaMode::Opaque;
        if (info.masked)
            out.alpha.x =
                material.alphaMode == fastgltf::AlphaMode::Mask ? material.alphaCutoff : 0.5f;
        // One transform for all of a material's textures: its colour's, else its normals'.
        fastgltf::TextureTransform const *transform = nullptr;
        if (material.pbrData.baseColorTexture and material.pbrData.baseColorTexture->transform)
            transform = &*material.pbrData.baseColorTexture->transform;
        else if (material.normalTexture and material.normalTexture->transform)
            transform = &*material.normalTexture->transform;
        if (transform != nullptr)
            info.uvTransform = {
                transform->uvScale[0],
                transform->uvScale[1],
                transform->uvOffset[0],
                transform->uvOffset[1]};
        auto const &pbr = material.pbrData;
        out.baseColor = {
            pbr.baseColorFactor[0],
            pbr.baseColorFactor[1],
            pbr.baseColorFactor[2],
            pbr.baseColorFactor[3]};
        out.textures.x = slot(pbr.baseColorTexture, false, info.masked);
        out.textures.y = slot(material.normalTexture, true);
        out.textures.z = slot(pbr.metallicRoughnessTexture, true);
        out.factors = {pbr.roughnessFactor, pbr.metallicFactor, 1.0f, 1.0f};
        if (material.normalTexture)
            out.factors.z = material.normalTexture->scale;
        if (material.occlusionTexture)
        {
            out.textures.w = slot(material.occlusionTexture, true);
            out.factors.w = material.occlusionTexture->strength;
        }
        else if (pbr.metallicRoughnessTexture)
        {
            std::optional<size_t> const image =
                imageOf(asset, pbr.metallicRoughnessTexture->textureIndex);
            if (image and packsOcclusion(asset.images[*image]))
                out.textures.w = out.textures.z;
        }
        out.emissiveTexture.x = slot(material.emissiveTexture, false);
        out.emission = glm::vec4(
            glm::vec3(
                material.emissiveFactor[0],
                material.emissiveFactor[1],
                material.emissiveFactor[2]) *
                material.emissiveStrength * kEmissionScale,
            0.0f);
        info.index = renderer.addMaterial(out);
        result.push_back(info);
    }
    result.push_back({renderer.addMaterial({})});
    return result;
}

// Appends one primitive, in model space, with its material.
void addPrimitive(
    fastgltf::Asset const &asset,
    fastgltf::Primitive const &primitive,
    glm::mat4 const &transform,
    MaterialInfo const &material,
    gfx::MeshData &mesh)
{
    auto const position = primitive.findAttribute("POSITION");
    auto const normal = primitive.findAttribute("NORMAL");
    if (position == primitive.attributes.end() or not primitive.indicesAccessor)
        return;
    auto const uv = primitive.findAttribute("TEXCOORD_0");
    auto const color = primitive.findAttribute("COLOR_0");
    fastgltf::Accessor const &positions = asset.accessors[position->accessorIndex];
    glm::mat3 const normalTransform = glm::transpose(glm::inverse(glm::mat3(transform)));
    size_t const firstVertex = mesh.vertices.size();
    size_t const firstIndex = mesh.indices.size();
    for (size_t idx = 0; idx != positions.count; ++idx)
    {
        glm::vec3 const p = glm::vec3(
            transform *
            glm::vec4(fastgltf::getAccessorElement<glm::vec3>(asset, positions, idx), 1.0f));
        glm::vec3 n(0.0f, 1.0f, 0.0f);
        if (normal != primitive.attributes.end())
            n = glm::normalize(
                normalTransform *
                fastgltf::getAccessorElement<glm::vec3>(
                    asset, asset.accessors[normal->accessorIndex], idx));
        glm::vec4 c(1.0f);
        if (color != primitive.attributes.end())
        {
            fastgltf::Accessor const &colors = asset.accessors[color->accessorIndex];
            c = colors.type == fastgltf::AccessorType::Vec4
                ? fastgltf::getAccessorElement<glm::vec4>(asset, colors, idx)
                : glm::vec4(fastgltf::getAccessorElement<glm::vec3>(asset, colors, idx), 1.0f);
        }
        glm::vec2 t(0.0f);
        if (uv != primitive.attributes.end())
            t = fastgltf::getAccessorElement<glm::vec2>(
                    asset, asset.accessors[uv->accessorIndex], idx) *
                    glm::vec2(material.uvTransform) +
                glm::vec2(material.uvTransform.z, material.uvTransform.w);
        // Alpha 1: an ordinary surface (0 marks the meadow's ground, 2 a mirror's glass).
        mesh.vertices.push_back(
            {glm::vec4(p, 0.0f), glm::vec4(n, 1.0f), glm::vec4(glm::vec3(c), 1.0f)});
        mesh.textured.push_back(
            {glm::vec4(t, static_cast<float>(material.index), 0.0f), glm::vec4(0.0f)});
    }
    fastgltf::Accessor const &indices = asset.accessors[*primitive.indicesAccessor];
    for (size_t idx = 0; idx != indices.count; ++idx)
        mesh.indices.push_back(
            static_cast<uint32_t>(firstVertex) +
            fastgltf::getAccessorElement<uint32_t>(asset, indices, idx));
    computeTangents(mesh, firstVertex, firstIndex);
}

// A file's bytes, read in one go (an istreambuf_iterator reads a byte at a time).
std::vector<char> readFile(std::filesystem::path const &file)
{
    std::ifstream stream(file, std::ios::binary | std::ios::ate);
    if (not stream)
        return {};
    std::streamsize const size = stream.tellg();
    if (size <= 0)
        return {};
    std::vector<char> bytes(static_cast<size_t>(size));
    stream.seekg(0);
    if (not stream.read(bytes.data(), size))
        return {};
    return bytes;
}

// One texture file, as a texture: BC7-compressed when the GPU supports it, from the cache keyed
// by the file's bytes.
uint32_t loadTexture(std::filesystem::path const &file, bool linear, gfx::Renderer &renderer)
{
    auto const decode = [&file, linear] -> std::optional<gfx::ImageData>
    {
        int width = 0;
        int height = 0;
        int channels = 0;
        stbi_uc *pixels = stbi_load(file.string().c_str(), &width, &height, &channels, 4);
        if (pixels == nullptr)
            return std::nullopt;
        gfx::ImageData image{
            .width = static_cast<uint32_t>(width),
            .height = static_cast<uint32_t>(height),
            .linear = linear,
            .rgba = std::vector<uint8_t>(pixels, pixels + static_cast<size_t>(width) * height * 4)};
        stbi_image_free(pixels);
        return image;
    };
    std::optional<gfx::ImageData> image;
    if (renderer.compressedTextures())
    {
        std::vector<char> const bytes = readFile(file);
        if (not bytes.empty())
            image = gfx::compressedTexture(std::as_bytes(std::span(bytes)), linear, decode);
    }
    if (not image)
        image = decode();
    if (not image)
        return gfx::TexturedMaterial::kNoTexture;
    return renderer.uploadTexture(*image);
}

} // namespace

std::optional<uint32_t> loadTextureSet(std::filesystem::path const &folder, gfx::Renderer &renderer)
{
    if (not std::filesystem::exists(folder / "diff.jpg"))
        return std::nullopt;
    gfx::TexturedMaterial material;
    material.textures.x = loadTexture(folder / "diff.jpg", false, renderer);
    material.textures.y = loadTexture(folder / "nor_gl.jpg", true, renderer);
    material.textures.z = loadTexture(folder / "arm.jpg", true, renderer);
    material.textures.w = material.textures.z; // ambient occlusion in red
    return renderer.addMaterial(material);
}

namespace
{

// Photoscans arrive with hundreds of thousands of triangles; their normal maps carry the fine
// detail, so each part is simplified to this many triangles at most (and its collision with it).
constexpr size_t kTriangleBudget = 25000;
constexpr float kSimplifyError = 0.05f; // the most the surface may move, relative to its size

// Simplifies `mesh` to `budget` triangles and drops the vertices no longer used. Attribute
// seams (where uv or normal change at one position) stay where they are.
void simplify(gfx::MeshData &mesh, size_t budget, float error)
{
    if (mesh.indices.size() / 3 <= budget)
        return;
    std::vector<uint32_t> indices(mesh.indices.size());
    size_t const count = meshopt_simplify(
        indices.data(),
        mesh.indices.data(),
        mesh.indices.size(),
        &mesh.vertices[0].position.x,
        mesh.vertices.size(),
        sizeof(gfx::Vertex),
        budget * 3,
        error);
    indices.resize(count);
    // Keep only the vertices the simplified triangles use, in their order of first use.
    std::vector<uint32_t> remap(mesh.vertices.size(), ~0u);
    gfx::MeshData kept;
    for (uint32_t &index : indices)
    {
        if (remap[index] == ~0u)
        {
            remap[index] = static_cast<uint32_t>(kept.vertices.size());
            kept.vertices.push_back(mesh.vertices[index]);
            kept.textured.push_back(mesh.textured[index]);
        }
        index = remap[index];
    }
    kept.indices = std::move(indices);
    mesh = std::move(kept);
}

// Cut-out foliage (leaf cards) can't be simplified like a surface: each card would collapse.
// Instead whole cards are dropped down to this many triangles, and the ones kept grow to cover
// about the same area, so the canopy stays as full.
constexpr size_t kFoliageBudget = 150000;
constexpr float kMaxCardGrowth = 3.0f;

// Levels of detail for the distance: coarser foliage (fewer, larger cards) and coarser surfaces,
// each drawn beyond so many times the model's radius (Renderer::setLevelOfDetail).
struct DetailLevel
{
    size_t triangles;
    float  maxGrowth; // foliage: how much larger its cards may grow
    float  error;     // surfaces: how far meshopt_simplify may move them
    float  ratio;
};
constexpr std::array<DetailLevel, 3> kFoliageLevels{{
    {30000, 5.0f, 0.0f, 4.0f},
    {8000, 7.0f, 0.0f, 8.0f},
    {2000, 10.0f, 0.0f, 16.0f},
}};
constexpr std::array<DetailLevel, 2> kSurfaceLevels{{
    {6000, 0.0f, 0.15f, 6.0f},
    {1500, 0.0f, 0.4f, 16.0f},
}};

uint32_t findRoot(std::vector<uint32_t> &parents, uint32_t vertex)
{
    while (parents[vertex] != vertex)
    {
        parents[vertex] = parents[parents[vertex]];
        vertex = parents[vertex];
    }
    return vertex;
}

gfx::MeshData thinFoliage(gfx::MeshData const &mesh, size_t budget, float maxGrowth)
{
    size_t const triangles = mesh.indices.size() / 3;
    if (triangles <= budget)
        return mesh;
    // Cards: the triangles joined by shared vertices.
    std::vector<uint32_t> parents(mesh.vertices.size());
    for (size_t idx = 0; idx != parents.size(); ++idx)
        parents[idx] = static_cast<uint32_t>(idx);
    for (size_t idx = 0; idx + 2 < mesh.indices.size(); idx += 3)
    {
        uint32_t const a = findRoot(parents, mesh.indices[idx]);
        parents[findRoot(parents, mesh.indices[idx + 1])] = a;
        parents[findRoot(parents, mesh.indices[idx + 2])] = a;
    }
    std::vector<glm::vec4> centers(mesh.vertices.size(), glm::vec4(0.0f)); // xyz sum, w count
    for (size_t idx = 0; idx != mesh.vertices.size(); ++idx)
        centers[findRoot(parents, static_cast<uint32_t>(idx))] +=
            glm::vec4(glm::vec3(mesh.vertices[idx].position), 1.0f);
    float const share = static_cast<float>(budget) / static_cast<float>(triangles);
    float const growth = std::min(1.0f / std::sqrt(share), maxGrowth);
    auto const kept = [&](uint32_t root) // a fixed choice per card, spread evenly
    { return static_cast<float>((root * 2654435761u) >> 8) / 16777216.0f < share; };

    gfx::MeshData thinned;
    thinned.masked = true;
    std::vector<uint32_t> remap(mesh.vertices.size(), ~0u);
    for (size_t idx = 0; idx + 2 < mesh.indices.size(); idx += 3)
    {
        uint32_t const root = findRoot(parents, mesh.indices[idx]);
        if (not kept(root))
            continue;
        glm::vec3 const center = glm::vec3(centers[root]) / centers[root].w;
        for (size_t corner = 0; corner != 3; ++corner)
        {
            uint32_t const vertex = mesh.indices[idx + corner];
            if (remap[vertex] == ~0u)
            {
                remap[vertex] = static_cast<uint32_t>(thinned.vertices.size());
                gfx::Vertex grown = mesh.vertices[vertex];
                glm::vec3 const p(grown.position);
                grown.position = glm::vec4(center + (p - center) * growth, grown.position.w);
                thinned.vertices.push_back(grown);
                thinned.textured.push_back(mesh.textured[vertex]);
            }
            thinned.indices.push_back(remap[vertex]);
        }
    }
    return thinned;
}

// Uploads `mesh` and, where it has many more triangles than the next level, its coarser levels
// for the distance, each made from `source` (the unthinned foliage, whose cards haven't grown).
gfx::MeshId uploadWithDetail(
    gfx::MeshData const &mesh,
    gfx::MeshData const &source,
    gfx::Renderer &renderer,
    std::span<DetailLevel const> levels)
{
    gfx::MeshId const id = renderer.uploadMesh(mesh);
    gfx::MeshId finer = id;
    size_t triangles = mesh.indices.size() / 3;
    for (DetailLevel const &level : levels)
    {
        if (triangles < 2 * level.triangles)
            break;
        gfx::MeshData coarse =
            mesh.masked ? thinFoliage(source, level.triangles, level.maxGrowth) : source;
        if (not mesh.masked)
            simplify(coarse, level.triangles, level.error);
        triangles = coarse.indices.size() / 3;
        gfx::MeshId const next = renderer.uploadMesh(coarse);
        renderer.setLevelOfDetail(finer, next, level.ratio);
        finer = next;
    }
    return id;
}

// The mesh built so far as a model on the GPU, with its triangles for collision.
StaticModel finishModel(gfx::MeshData mesh, gfx::Renderer &renderer)
{
    simplify(mesh, kTriangleBudget, kSimplifyError);
    StaticModel model;
    model.boundsMin = glm::vec3(std::numeric_limits<float>::max());
    model.boundsMax = glm::vec3(std::numeric_limits<float>::lowest());
    model.positions.reserve(mesh.vertices.size());
    for (gfx::Vertex const &vertex : mesh.vertices)
    {
        glm::vec3 const p(vertex.position);
        model.positions.push_back(p);
        model.boundsMin = glm::min(model.boundsMin, p);
        model.boundsMax = glm::max(model.boundsMax, p);
    }
    model.indices = mesh.indices;
    model.mesh = uploadWithDetail(mesh, mesh, renderer, kSurfaceLevels);
    return model;
}

} // namespace

std::expected<std::map<std::string, StaticModel>, std::string> loadStaticModels(
    std::filesystem::path const &file, gfx::Renderer &renderer, std::set<std::string> const &parts)
{
    auto data = fastgltf::GltfDataBuffer::FromPath(file);
    if (data.error() != fastgltf::Error::None)
        return std::unexpected(std::format("Cannot read {}", file.string()));
    fastgltf::Parser parser(
        fastgltf::Extensions::KHR_materials_emissive_strength |
        fastgltf::Extensions::KHR_texture_transform);
    // Images stay as their files: the file names tell packed occlusion maps apart.
    auto loaded =
        parser.loadGltf(data.get(), file.parent_path(), fastgltf::Options::LoadExternalBuffers);
    if (loaded.error() != fastgltf::Error::None)
        return std::unexpected(
            std::format(
                "Cannot parse {}: {}",
                file.filename().string(),
                fastgltf::getErrorMessage(loaded.error())));
    fastgltf::Asset const &asset = loaded.get();
    if (asset.scenes.empty())
        return std::unexpected(std::format("{} has no scene", file.filename().string()));

    std::map<TextureKey, uint32_t> const slots =
        uploadTextures(asset, file.parent_path(), renderer);
    std::vector<MaterialInfo> const materials = addMaterials(asset, slots, renderer);
    gfx::MeshData mesh;   // the part's solid surfaces
    gfx::MeshData masked; // and its cut-out ones (foliage)
    auto const addMesh = [&](fastgltf::Node const &node, glm::mat4 const &transform)
    {
        for (fastgltf::Primitive const &primitive : asset.meshes[*node.meshIndex].primitives)
        {
            MaterialInfo const &material =
                materials[primitive.materialIndex.value_or(materials.size() - 1)];
            addPrimitive(asset, primitive, transform, material, material.masked ? masked : mesh);
        }
    };

    std::map<std::string, StaticModel> models;
    for (std::string const &part : parts)
    {
        mesh = {};
        masked = {};
        fastgltf::iterateSceneNodes(
            asset,
            asset.defaultScene.value_or(0),
            fastgltf::math::fmat4x4(),
            [&](fastgltf::Node const &node, fastgltf::math::fmat4x4 const &matrix)
            {
                if (not node.meshIndex)
                    return;
                if (part.empty()) // the whole scene, as laid out
                {
                    glm::mat4 transform;
                    std::memcpy(&transform, matrix.data(), sizeof(transform));
                    addMesh(node, transform);
                }
                else if (node.name == part) // one piece of a kit, around its own origin
                    addMesh(node, glm::mat4(1.0f));
            });
        if (mesh.vertices.empty() and masked.vertices.empty())
            return std::unexpected(
                std::format("{} has no triangles in '{}'", file.filename().string(), part));
        StaticModel model =
            mesh.vertices.empty() ? StaticModel{} : finishModel(std::move(mesh), renderer);
        model.solid = not model.indices.empty();
        if (not masked.vertices.empty())
        {
            masked.masked = true;
            model.foliage = uploadWithDetail(
                thinFoliage(masked, kFoliageBudget, kMaxCardGrowth),
                masked,
                renderer,
                kFoliageLevels);
        }
        models.emplace(part, std::move(model));
    }
    return models;
}

} // namespace grphx
