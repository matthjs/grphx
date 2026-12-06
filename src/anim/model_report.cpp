#include "anim/model_report.hpp"

#include "anim/model_overrides.hpp"
#include "core/log.hpp"
#include "core/paths.hpp"

#include <simdjson.h>
#include <stb_image.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <format>
#include <fstream>
#include <iterator>
#include <map>
#include <optional>
#include <set>
#include <span>
#include <string_view>
#include <utility>

namespace grphx
{

namespace
{

using Element = simdjson::dom::element;
using Result = simdjson::simdjson_result<Element>; // a lookup that may have failed

// The JSON and the binary chunk of a .glb / .vrm, or the JSON of a .gltf.
struct ModelFile
{
    std::string          json;
    std::vector<uint8_t> binary;
};

std::optional<ModelFile> readModelFile(std::filesystem::path const &path)
{
    std::ifstream stream(path, std::ios::binary);
    std::vector<uint8_t> const bytes{std::istreambuf_iterator<char>(stream), {}};
    if (bytes.size() < 20)
        return std::nullopt;
    if (std::memcmp(bytes.data(), "glTF", 4) != 0)
        return ModelFile{.json = std::string(bytes.begin(), bytes.end()), .binary = {}};
    auto const word = [&](size_t offset)
    {
        uint32_t value = 0;
        std::memcpy(&value, bytes.data() + offset, 4);
        return value;
    };
    ModelFile file;
    size_t offset = 12;
    while (offset + 8 <= bytes.size())
    {
        uint32_t const length = word(offset);
        uint32_t const type = word(offset + 4);
        if (offset + 8 + length > bytes.size())
            break;
        auto const begin = bytes.begin() + static_cast<std::ptrdiff_t>(offset + 8);
        if (type == 0x4E4F534A) // "JSON"
            file.json.assign(begin, begin + length);
        else if (type == 0x004E4942) // "BIN"
            file.binary.assign(begin, begin + length);
        offset += 8 + length;
    }
    return file;
}

std::string_view text(Result value, std::string_view fallback = "")
{
    std::string_view result;
    if (value.get_string().get(result))
        return fallback;
    return result;
}

std::vector<Element> items(Result value)
{
    simdjson::dom::array array;
    if (value.get_array().get(array))
        return {};
    return {array.begin(), array.end()};
}

int64_t integer(Result value, int64_t fallback = -1)
{
    int64_t result = 0;
    if (value.get_int64().get(result))
        return fallback;
    return result;
}

double number(Result value, double fallback = 0.0)
{
    double result = 0.0;
    if (value.get_double().get(result))
        return fallback;
    return result;
}

// A value as short text: strings as they are, numbers and booleans formatted, else JSON.
std::string shortValue(Result value)
{
    if (value.error())
        return "-";
    Element const element = value.value_unsafe();
    if (element.is_string())
        return std::string(text(Result(Element(element))));
    std::string json = simdjson::minify(element);
    if (json.size() > 80)
        json = json.substr(0, 77) + "...";
    return json;
}

// The VRM 1.0 humanoid bones a model needs; the others are optional.
constexpr std::array<std::string_view, 15> kRequiredBones{
    "hips",
    "spine",
    "head",
    "leftUpperLeg",
    "leftLowerLeg",
    "leftFoot",
    "rightUpperLeg",
    "rightLowerLeg",
    "rightFoot",
    "leftUpperArm",
    "leftLowerArm",
    "leftHand",
    "rightUpperArm",
    "rightLowerArm",
    "rightHand",
};

// Humanoid bone name -> node, from the VRM extension.
std::map<std::string, int64_t, std::less<>> humanoidBones(Element document)
{
    std::map<std::string, int64_t, std::less<>> bones;
    simdjson::dom::object vrm1;
    if (not document["extensions"]["VRMC_vrm"]["humanoid"]["humanBones"].get(vrm1))
        for (auto const field : vrm1)
            bones[std::string(field.key)] = integer(field.value["node"]);
    for (Element const bone : items(document["extensions"]["VRM"]["humanoid"]["humanBones"]))
        bones[std::string(text(bone["bone"]))] = integer(bone["node"]);
    return bones;
}

std::string morphNames(Element mesh)
{
    std::vector<Element> names = items(mesh["extras"]["targetNames"]);
    if (names.empty())
        for (Element const primitive : items(mesh["primitives"]))
            if (names = items(primitive["extras"]["targetNames"]); not names.empty())
                break;
    size_t targets = 0;
    for (Element const primitive : items(mesh["primitives"]))
        targets = std::max(targets, items(primitive["targets"]).size());
    if (targets == 0)
        return {};
    std::string result = std::format("{} blend shapes", targets);
    if (names.empty())
        return result;
    result += ':';
    for (size_t idx = 0; idx != names.size(); ++idx)
    {
        if (idx == 24)
        {
            result += std::format(" ... ({} more)", names.size() - idx);
            break;
        }
        result += std::format(" {}", text(Result(Element(names[idx]))));
    }
    return result;
}

// The words that mark a chain as upper- or lower-body tissue, hair or cloth. Mirrors the
// classification the game applies to spring chains (see vrm.cpp).
constexpr std::array<std::string_view, 2> kUpperTissueWords{"bust", "breast"};
constexpr std::array<std::string_view, 4> kLowerTissueWords{"jiggle", "glute", "buttock", "hip"};

bool containsAnyWord(std::string_view lowered, std::span<std::string_view const> words)
{
    return std::ranges::any_of(
        words, [&](std::string_view word) { return lowered.contains(word); });
}

std::string_view springKind(std::string_view text)
{
    std::string lower(text);
    std::ranges::transform(
        lower, lower.begin(), [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
    if (containsAnyWord(lower, kUpperTissueWords))
        return "upper tissue";
    if (containsAnyWord(lower, kLowerTissueWords))
        return "lower tissue";
    if (lower.contains("hair"))
        return "hair";
    return "cloth";
}

} // namespace

std::vector<std::filesystem::path> findModels(std::string const &name)
{
    std::filesystem::path const direct(name);
    if (std::filesystem::is_regular_file(direct))
        return {direct};
    std::vector<std::filesystem::path> found;
    std::filesystem::path const assets = paths::assetDirectory();
    for (std::filesystem::path const &directory : {assets, assets / "private"})
    {
        std::error_code error;
        for (auto const &entry : std::filesystem::directory_iterator(directory, error))
        {
            std::string const extension = entry.path().extension().string();
            if ((extension == ".glb" or extension == ".gltf" or extension == ".vrm") and
                entry.path().filename().string().starts_with(name))
                found.push_back(entry.path());
        }
    }
    std::ranges::sort(found);
    return found;
}

bool printModelReport(std::filesystem::path const &path)
{
    std::optional<ModelFile> const file = readModelFile(path);
    simdjson::dom::parser parser;
    Element document;
    if (not file or parser.parse(file->json).get(document))
    {
        log::error("Cannot read {} as glTF", path.string());
        return false;
    }
    std::string_view const version = not document["extensions"]["VRMC_vrm"].error() ? "VRM 1.0"
        : not document["extensions"]["VRM"].error()                                 ? "VRM 0.x"
                                                                                    : "glTF";
    std::vector<Element> const nodes = items(document["nodes"]);
    std::vector<Element> const meshes = items(document["meshes"]);
    std::vector<Element> const materials = items(document["materials"]);
    std::vector<Element> const textures = items(document["textures"]);
    std::vector<Element> const images = items(document["images"]);
    std::vector<Element> const accessors = items(document["accessors"]);
    std::vector<Element> const views = items(document["bufferViews"]);
    log::info(
        "Model {} ({}): {} nodes, {} meshes, {} materials, {} images, {} skins",
        path.filename().string(),
        version,
        nodes.size(),
        meshes.size(),
        materials.size(),
        images.size(),
        items(document["skins"]).size());
    std::vector<std::string> hints;

    // Humanoid bones.
    std::map<std::string, int64_t, std::less<>> const bones = humanoidBones(document);
    std::string missing;
    for (std::string_view const bone : kRequiredBones)
        if (not bones.contains(bone))
            missing += std::format(" {}", bone);
    if (bones.empty())
        log::info("Humanoid bones: none listed (the game guesses them from bone names)");
    else
        log::info(
            "Humanoid bones: {} mapped{}",
            bones.size(),
            missing.empty() ? std::string(", all required ones present")
                            : std::format(", missing:{}", missing));
    if (not bones.empty() and not missing.empty())
        hints.push_back(std::format("required humanoid bones are missing:{}", missing));

    // Meshes, by the nodes that place them.
    auto const count = [&](int64_t accessor)
    {
        return accessor >= 0 and static_cast<size_t>(accessor) < accessors.size()
            ? integer(accessors[static_cast<size_t>(accessor)]["count"], 0)
            : 0;
    };
    int64_t totalTriangles = 0;
    log::info("Meshes (node / mesh: vertices, triangles, materials, blend shapes):");
    for (Element const node : nodes)
    {
        int64_t const mesh = integer(node["mesh"]);
        if (mesh < 0 or static_cast<size_t>(mesh) >= meshes.size())
            continue;
        Element const data = meshes[static_cast<size_t>(mesh)];
        int64_t vertices = 0;
        int64_t triangles = 0;
        std::set<int64_t> used;
        for (Element const primitive : items(data["primitives"]))
        {
            int64_t const positions = count(integer(primitive["attributes"]["POSITION"]));
            vertices += positions;
            int64_t const indices = integer(primitive["indices"]);
            triangles += (indices >= 0 ? count(indices) : positions) / 3;
            used.insert(integer(primitive["material"]));
        }
        totalTriangles += triangles;
        std::string materialList;
        for (int64_t const material : used)
            materialList += std::format(" {}", material);
        std::string const morphs = morphNames(data);
        log::info(
            "  {} / {}: {} vertices, {} triangles, materials{}{}{}",
            text(node["name"], "(unnamed)"),
            text(data["name"], "(unnamed)"),
            vertices,
            triangles,
            materialList,
            node["skin"].error() ? ", rigid" : ", skinned",
            morphs.empty() ? std::string() : ", " + morphs);
    }
    log::info("  total: {} triangles", totalTriangles);
    if (totalTriangles > 100000)
        hints.push_back(std::format("{} triangles is heavy for a game character", totalTriangles));

    // Materials.
    std::vector<Element> const legacyShaders =
        items(document["extensions"]["VRM"]["materialProperties"]);
    std::map<int64_t, std::vector<size_t>> imageUsers;
    log::info("Materials (index name: alpha, base colour, texture, shader):");
    for (size_t idx = 0; idx != materials.size(); ++idx)
    {
        Element const material = materials[idx];
        int64_t const texture =
            integer(material["pbrMetallicRoughness"]["baseColorTexture"]["index"]);
        int64_t image = -1;
        if (texture >= 0 and static_cast<size_t>(texture) < textures.size())
            image = integer(textures[static_cast<size_t>(texture)]["source"]);
        if (image >= 0)
            imageUsers[image].push_back(idx);
        std::string_view shader = "standard";
        if (not material["extensions"]["VRMC_materials_mtoon"].error())
            shader = "MToon";
        else if (idx < legacyShaders.size())
            shader = text(legacyShaders[idx]["shader"], "standard");
        else if (not material["extensions"]["KHR_materials_unlit"].error())
            shader = "unlit";
        log::info(
            "  {} {}: {}, colour {}, {}, {}",
            idx,
            text(material["name"], "(unnamed)"),
            text(material["alphaMode"], "OPAQUE"),
            shortValue(material["pbrMetallicRoughness"]["baseColorFactor"]),
            image >= 0 ? std::format("image {}", image) : std::string("no texture"),
            shader);
    }

    // Images, with their pixel sizes.
    log::info("Images (index name: size, bytes, used by materials):");
    for (size_t idx = 0; idx != images.size(); ++idx)
    {
        Element const image = images[idx];
        std::span<uint8_t const> bytes;
        std::vector<uint8_t> external;
        int64_t const view = integer(image["bufferView"]);
        if (view >= 0 and static_cast<size_t>(view) < views.size())
        {
            auto const offset =
                static_cast<size_t>(integer(views[static_cast<size_t>(view)]["byteOffset"], 0));
            auto const length =
                static_cast<size_t>(integer(views[static_cast<size_t>(view)]["byteLength"], 0));
            if (offset + length <= file->binary.size())
                bytes = std::span(file->binary).subspan(offset, length);
        }
        else if (
            std::string_view const uri = text(image["uri"]);
            not uri.empty() and not uri.starts_with("data:"))
        {
            std::ifstream stream(path.parent_path() / std::filesystem::path(uri), std::ios::binary);
            external.assign(std::istreambuf_iterator<char>(stream), {});
            bytes = external;
        }
        int width = 0;
        int height = 0;
        int channels = 0;
        bool const known = not bytes.empty() and
            stbi_info_from_memory(
                bytes.data(), static_cast<int>(bytes.size()), &width, &height, &channels);
        std::string users;
        for (size_t const material : imageUsers[static_cast<int64_t>(idx)])
            users += std::format(" {}", material);
        log::info(
            "  {} {}: {}, {} KB, materials{}",
            idx,
            text(image["name"], "(unnamed)"),
            known ? std::format("{}x{}", width, height) : std::string("unknown size"),
            bytes.size() / 1024,
            users.empty() ? std::string(" (none: normal, emission or other maps)") : users);
        if (known and std::max(width, height) > 4096)
            hints.push_back(
                std::format("image {} is {}x{}: 2048 is plenty in a game", idx, width, height));
    }

    // Spring bones and expressions.
    auto const extensions = document["extensions"];
    size_t const chains = items(extensions["VRMC_springBone"]["springs"]).size() +
        items(extensions["VRM"]["secondaryAnimation"]["boneGroups"]).size();
    size_t const colliders = items(extensions["VRMC_springBone"]["colliders"]).size() +
        items(extensions["VRM"]["secondaryAnimation"]["colliderGroups"]).size();
    log::info("Spring bones: {} chains, {} colliders (or collider groups)", chains, colliders);
    // Each chain by its first joint's node name, which spring overrides match.
    auto const nodeName = [&](int64_t node)
    {
        return node >= 0 and std::cmp_less(node, nodes.size())
            ? text(Result(Element(nodes[static_cast<size_t>(node)]))["name"], "?")
            : std::string_view("?");
    };
    // A chain's size, in metres, is what a soft tissue spring carries: its largest joint radius
    // and how long it runs. The kind is the game's own classification, so the names below match
    // what the simulation treats as upper- or lower-body tissue, hair or cloth.
    for (Element const chain : items(extensions["VRMC_springBone"]["springs"]))
    {
        std::vector<Element> const joints = items(chain["joints"]);
        if (joints.empty())
            continue;
        std::string_view const name = text(chain["name"], "(unnamed)");
        std::string jointsText = std::string(name);
        float maxRadius = 0.0f;
        for (Element const joint : joints)
        {
            jointsText += ' ';
            jointsText += nodeName(integer(joint["node"]));
            auto const radius = static_cast<float>(number(joint["hitRadius"], 0.0));
            maxRadius = std::max(maxRadius, radius);
        }
        log::info(
            "  {}: {}, from {}, {} joints, hit radius {:.1f} mm",
            springKind(jointsText),
            name,
            nodeName(integer(joints.front()["node"])),
            joints.size(),
            maxRadius * 1000.0f);
    }
    for (Element const group : items(extensions["VRM"]["secondaryAnimation"]["boneGroups"]))
    {
        std::string roots;
        std::string_view const name = text(group["comment"], "(unnamed)");
        std::string jointsText = std::string(name);
        for (Element const bone : items(group["bones"]))
        {
            roots += std::format(" {}", nodeName(integer(Result(Element(bone)))));
            jointsText += ' ';
            jointsText += nodeName(integer(Result(Element(bone))));
        }
        auto const radius = static_cast<float>(number(group["hitRadius"], 0.0));
        log::info(
            "  {}: {}, from{}, {} joints, hit radius {:.1f} mm",
            springKind(jointsText),
            name,
            roots,
            items(group["bones"]).size(),
            radius * 1000.0f);
    }
    std::string expressions;
    for (Element const group : items(extensions["VRM"]["blendShapeMaster"]["blendShapeGroups"]))
        expressions += std::format(" {}", text(group["presetName"], text(group["name"])));
    for (char const *kind : {"preset", "custom"})
        if (simdjson::dom::object table; not extensions["VRMC_vrm"]["expressions"][kind].get(table))
            for (auto const field : table)
                expressions += std::format(" {}", field.key);
    log::info("Expressions:{}", expressions.empty() ? std::string(" none") : expressions);

    if (std::filesystem::path const overrides = overridesPath(path);
        std::filesystem::is_regular_file(overrides))
    {
        std::string variants;
        for (std::string const &variant : modelVariants(path))
            variants += std::format(" \"{}\"", variant);
        log::info(
            "Overrides: {}{}",
            overrides.filename().string(),
            variants.empty() ? std::string() : " with variants" + variants);
        ModelOverrides const settings = loadModelOverrides(path);
        if (settings.skinMaterial)
            log::info("  Skin source material: {}", *settings.skinMaterial);
        for (auto const &[name, material] : settings.materials)
            if (material.skinRegion)
                log::info("  Garment binding: {} -> {}", name, *material.skinRegion);
    }
    else
        log::info("Overrides: none ({} would hold them)", overrides.filename().string());

    for (std::string const &hint : hints)
        log::info("Hint: {}", hint);
    return true;
}

} // namespace grphx
