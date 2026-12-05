#include "anim/model_overrides.hpp"

#include <simdjson.h>

#include <cmath>
#include <format>
#include <utility>

namespace grphx
{

namespace
{

using Element = simdjson::dom::element;

std::string read(Element value, float &out)
{
    double number = 0.0;
    if (value.get_double().get(number))
        return "expected a number";
    out = static_cast<float>(number);
    return {};
}

std::string read(Element value, std::string &out)
{
    std::string_view text;
    if (value.get_string().get(text))
        return "expected a string";
    out = text;
    return {};
}

// A colour: [r, g, b] or [r, g, b, a], linear, 0 to 1.
std::string read(Element value, glm::vec4 &out)
{
    simdjson::dom::array array;
    if (value.get_array().get(array) or (array.size() != 3 and array.size() != 4))
        return "expected [r, g, b] or [r, g, b, a]";
    glm::vec4 color(1.0f);
    glm::length_t component = 0;
    for (Element const entry : array)
        if (std::string const error = read(entry, color[component++]); not error.empty())
            return error;
    out = color;
    return {};
}

// A scale: one number for all axes, or [x, y, z].
std::string read(Element value, glm::vec3 &out)
{
    if (float uniform = 0.0f; read(value, uniform).empty())
    {
        out = glm::vec3(uniform);
        return {};
    }
    simdjson::dom::array array;
    if (value.get_array().get(array) or array.size() != 3)
        return "expected a number or [x, y, z]";
    glm::length_t component = 0;
    for (Element const entry : array)
        if (std::string const error = read(entry, out[component++]); not error.empty())
            return error;
    return {};
}

std::string readStrings(Element value, std::vector<std::string> &out)
{
    simdjson::dom::array array;
    if (value.get_array().get(array))
        return "expected an array of names";
    for (Element const entry : array)
        if (std::string const error = read(entry, out.emplace_back()); not error.empty())
            return error;
    return {};
}

std::string
readMaterial(Element value, std::filesystem::path const &directory, MaterialOverride &material)
{
    simdjson::dom::object object;
    if (value.get_object().get(object))
        return "expected an object";
    for (auto const field : object)
    {
        std::string_view const key = field.key;
        std::string error;
        if (key == "color")
            error = read(field.value, material.color.emplace());
        else if (key == "tint")
            error = read(field.value, material.tint);
        else if (key == "texture")
        {
            std::string file;
            if (bool none = false; not field.value.get_bool().get(none) and not none)
                material.noTexture = true;
            else if (error = read(field.value, file); error.empty())
                material.texture = directory / file;
            else
                error = "expected a PNG file, or false for none";
        }
        else if (key == "skinRegion")
            error = read(field.value, material.skinRegion.emplace());
        else if (key == "cutoff")
            error = read(field.value, material.cutoff.emplace());
        else if (key == "comment")
            continue;
        else
            error = "unknown key (color, tint, texture, cutoff, skinRegion)";
        if (not error.empty())
            return std::format("key \"{}\": {}", key, error);
    }
    return {};
}

std::string readTweak(Element value, EmoteTweak &tweak)
{
    simdjson::dom::object object;
    if (value.get_object().get(object))
        return "expected an object";
    for (auto const field : object)
    {
        std::string_view const key = field.key;
        std::string error;
        if (key == "armSpread")
            error = read(field.value, tweak.armSpread);
        else if (key == "legSpread")
            error = read(field.value, tweak.legSpread);
        else if (key == "contacts")
        {
            if (field.value.get_bool().get(tweak.contacts))
                error = "expected true or false";
        }
        else if (key == "comment")
            continue;
        else
            error = "unknown key (armSpread, legSpread, contacts)";
        if (error.empty() and std::abs(tweak.armSpread) + std::abs(tweak.legSpread) > 90.0f)
            error = "spreads are degrees, and this many would break the pose";
        if (not error.empty())
            return std::format("key \"{}\": {}", key, error);
    }
    return {};
}

std::string readSpring(Element value, SpringOverride &spring)
{
    simdjson::dom::object object;
    if (value.get_object().get(object))
        return "expected an object";
    for (auto const field : object)
    {
        std::string_view const key = field.key;
        std::string error;
        if (key == "match")
            error = read(field.value, spring.match);
        else if (key == "stiffness")
            error = read(field.value, spring.stiffness);
        else if (key == "drag")
            error = read(field.value, spring.drag);
        else if (key == "gravity")
            error = read(field.value, spring.gravity);
        else if (key == "comment")
            continue;
        else
            error = "unknown key (match, stiffness, drag, gravity)";
        if (error.empty() and key != "match" and
            (spring.stiffness < 0.0f or spring.drag < 0.0f or spring.gravity < 0.0f))
            error = "must not be negative";
        if (not error.empty())
            return std::format("key \"{}\": {}", key, error);
    }
    return {};
}

// Reads the keys of one level (the top level or a variant) into `out`.
void readLevel(
    simdjson::dom::object object,
    std::filesystem::path const &directory,
    std::string_view where,
    ModelOverrides &out)
{
    for (auto const field : object)
    {
        std::string_view const key = field.key;
        std::string error;
        simdjson::dom::object entries;
        bool const named =
            key == "materials" or key == "images" or key == "bones" or key == "emotes";
        if (named and field.value.get_object().get(entries))
            error = "expected an object of names";
        else if (key == "skinMaterial")
        {
            std::string name;
            error = read(field.value, name);
            if (error.empty() and name.empty())
                error = "expected a named material";
            if (error.empty())
                out.skinMaterial = name;
        }
        else if (key == "hide")
            error = readStrings(field.value, out.hide);
        else if (key == "materials")
            for (auto const entry : entries)
            {
                MaterialOverride material;
                if (error = readMaterial(entry.value, directory, material); not error.empty())
                {
                    error = std::format("\"{}\": {}", entry.key, error);
                    break;
                }
                out.materials[std::string(entry.key)] = material;
            }
        else if (key == "images")
            for (auto const entry : entries)
            {
                std::string file;
                if (error = read(entry.value, file); not error.empty())
                {
                    error = std::format("\"{}\": expected a PNG file", entry.key);
                    break;
                }
                out.images[std::string(entry.key)] = directory / file;
            }
        else if (key == "bones")
            for (auto const entry : entries)
            {
                simdjson::dom::object bone;
                Element value;
                glm::vec3 scale(1.0f);
                if (entry.value.get_object().get(bone) or bone.size() != 1 or
                    bone["scale"].get(value) or not read(value, scale).empty())
                {
                    error =
                        std::format(R"("{}": expected {{"scale": 1.1 or [x, y, z]}})", entry.key);
                    break;
                }
                out.boneScales[std::string(entry.key)] = scale;
            }
        else if (key == "emotes")
            for (auto const entry : entries)
            {
                EmoteTweak tweak;
                if (error = readTweak(entry.value, tweak); not error.empty())
                {
                    error = std::format("\"{}\": {}", entry.key, error);
                    break;
                }
                out.emotes[std::string(entry.key)] = tweak;
            }
        else if (key == "springs")
        {
            simdjson::dom::array array;
            if (field.value.get_array().get(array))
                error = "expected an array";
            else
                for (Element const entry : array)
                    if (error = readSpring(entry, out.springs.emplace_back()); not error.empty())
                        break;
        }
        else if (key == "variants" or key == "comment")
            continue; // variants are read on request
        else
            error = "unknown key (hide, materials, images, bones, springs, emotes, variants, "
                    "skinMaterial)";
        if (not error.empty())
            out.errors.push_back(
                std::format(
                    "{}{} key \"{}\": {}", out.path.filename().string(), where, key, error));
    }
}

} // namespace

std::filesystem::path overridesPath(std::filesystem::path const &model)
{
    std::filesystem::path path = model;
    path += ".json";
    return path;
}

ModelOverrides loadModelOverrides(std::filesystem::path const &model, std::string_view variant)
{
    ModelOverrides overrides;
    std::filesystem::path const path = overridesPath(model);
    if (not std::filesystem::is_regular_file(path))
        return overrides;
    overrides.path = path;
    simdjson::dom::parser parser;
    simdjson::dom::object document;
    if (auto const error = parser.load(path.string()).get(document))
    {
        overrides.errors.push_back(
            std::format("{}: {}", path.filename().string(), simdjson::error_message(error)));
        return overrides;
    }
    readLevel(document, path.parent_path(), "", overrides);
    if (variant.empty())
        return overrides;
    simdjson::dom::object level;
    if (document["variants"][variant].get(level))
        overrides.errors.push_back(
            std::format("{}: no variant \"{}\"", path.filename().string(), variant));
    else
        readLevel(level, path.parent_path(), std::format(" variant \"{}\"", variant), overrides);
    return overrides;
}

std::vector<std::string> modelVariants(std::filesystem::path const &model)
{
    std::filesystem::path const path = overridesPath(model);
    if (not std::filesystem::is_regular_file(path))
        return {};
    simdjson::dom::parser parser;
    simdjson::dom::object variants;
    if (parser.load(path.string())["variants"].get(variants))
        return {};
    std::vector<std::string> names;
    for (auto const field : variants)
        names.emplace_back(field.key);
    return names;
}

} // namespace grphx
