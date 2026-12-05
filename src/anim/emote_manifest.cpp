#include "anim/emote_manifest.hpp"

#include <simdjson.h>

#include <algorithm>
#include <array>
#include <format>
#include <string_view>
#include <utility>

namespace grphx
{

namespace
{

using Element = simdjson::dom::element;

constexpr std::array<std::pair<std::string_view, BodyPart>, 7> kBodyParts{{
    {"fullBody", BodyPart::FullBody},
    {"upperBody", BodyPart::UpperBody},
    {"lowerBody", BodyPart::LowerBody},
    {"arms", BodyPart::Arms},
    {"leftArm", BodyPart::LeftArm},
    {"rightArm", BodyPart::RightArm},
    {"head", BodyPart::Head},
}};

// Reads one value into `out`; returns an error message, empty on success.
std::string read(Element value, std::string &out)
{
    std::string_view text;
    if (value.get_string().get(text))
        return "expected a string";
    out = text;
    return {};
}

std::string read(Element value, bool &out)
{
    if (value.get_bool().get(out))
        return "expected true or false";
    return {};
}

std::string read(Element value, float &out)
{
    double number = 0.0;
    if (value.get_double().get(number))
        return "expected a number";
    out = static_cast<float>(number);
    return {};
}

std::string read(Element value, BodyPart &out)
{
    std::string_view text;
    if (value.get_string().get(text))
        return "expected a body part name";
    for (auto const &[name, part] : kBodyParts)
        if (name == text)
        {
            out = part;
            return {};
        }
    return std::format(
        "unknown body part \"{}\" (fullBody, upperBody, lowerBody, arms, leftArm, rightArm, head)",
        text);
}

std::string_view fraction(float value)
{
    if (value < 0.0f or value > 1.0f)
        return "must be between 0 and 1";
    return {};
}

std::string readLayer(Element value, EmoteLayer &layer)
{
    simdjson::dom::object object;
    if (value.get_object().get(object))
        return "expected an object";
    for (auto const field : object)
    {
        std::string_view const key = field.key;
        std::string error;
        if (key == "file")
            error = read(field.value, layer.file);
        else if (key == "clip")
            error = read(field.value, layer.clip);
        else if (key == "part")
            error = read(field.value, layer.part);
        else if (key == "additive")
            error = read(field.value, layer.additive);
        else if (key == "weight")
            error = read(field.value, layer.weight);
        else if (key == "start")
            error = read(field.value, layer.start);
        else if (key == "span")
            error = read(field.value, layer.span);
        else
            error = "unknown key";
        if (error.empty() and (key == "start" or key == "span" or key == "weight"))
            error = fraction(
                key == "start"      ? layer.start
                    : key == "span" ? layer.span
                                    : layer.weight);
        if (not error.empty())
            return std::format(R"(layer key "{}": {})", key, error);
    }
    if (layer.file.empty() or layer.clip.empty())
        return R"(a layer needs "file" and "clip")";
    return {};
}

std::string readContact(Element value, EmoteContact &contact)
{
    simdjson::dom::object object;
    if (value.get_object().get(object))
        return "expected an object";
    for (auto const field : object)
    {
        std::string_view const key = field.key;
        std::string error;
        if (key == "limb")
            error = read(field.value, contact.limb);
        else if (key == "on")
            error = read(field.value, contact.on);
        else if (key == "from")
            error = read(field.value, contact.from);
        else if (key == "to")
            error = read(field.value, contact.to);
        else
            error = "unknown key (limb, on, from, to)";
        if (error.empty() and (key == "from" or key == "to"))
            error = fraction(key == "from" ? contact.from : contact.to);
        if (not error.empty())
            return std::format(R"(contact key "{}": {})", key, error);
    }
    constexpr std::array<std::string_view, 8> kLimbs{
        "leftHand",
        "rightHand",
        "leftFoot",
        "rightFoot",
        "leftForearm",
        "rightForearm",
        "leftShin",
        "rightShin"};
    if (std::ranges::find(kLimbs, contact.limb) == kLimbs.end())
        return std::format(R"(unknown contact "limb": "{}")", contact.limb);
    if ((contact.limb.ends_with("Forearm") or contact.limb.ends_with("Shin")) and
        contact.on != "ground")
        return "forearms and shins can only touch the ground";
    bool const hand = contact.limb.ends_with("Hand");
    bool const known = contact.on == "ground" or (hand and contact.on == "otherHand") or
        std::ranges::find(kContactTargets, contact.on) != kContactTargets.end();
    if (not known)
    {
        std::string targets = hand ? "ground, otherHand" : "ground";
        for (std::string_view const target : kContactTargets)
            targets += std::format(", {}", target);
        return std::format(R"(contact "on": "{}" is not one of: {})", contact.on, targets);
    }
    if (contact.from >= contact.to)
        return R"(contact "from" must be before "to")";
    return {};
}

std::string readEmote(Element value, Emote &emote)
{
    simdjson::dom::object object;
    if (value.get_object().get(object))
        return "expected an object";
    std::string builtin;
    for (auto const field : object)
    {
        std::string_view const key = field.key;
        std::string error;
        if (key == "name")
            error = read(field.value, emote.name);
        else if (key == "file")
            error = read(field.value, emote.file);
        else if (key == "clip")
            error = read(field.value, emote.clip);
        else if (key == "builtin")
            error = read(field.value, builtin);
        else if (key == "start")
            error = read(field.value, emote.start);
        else if (key == "span")
            error = read(field.value, emote.span);
        else if (key == "loop")
            error = read(field.value, emote.loop);
        else if (key == "hold")
            error = read(field.value, emote.hold);
        else if (key == "then")
            error = read(field.value, emote.then);
        else if (key == "hidden")
            error = read(field.value, emote.hidden);
        else if (key == "reverse")
            error = read(field.value, emote.reverse);
        else if (key == "mirror")
            error = read(field.value, emote.mirror);
        else if (key == "rate")
            error = read(field.value, emote.rate);
        else if (key == "stance")
            error = read(field.value, emote.stance);
        else if (key == "talks")
            error = read(field.value, emote.talks);
        else if (key == "glides")
            error = read(field.value, emote.glides);
        else if (key == "layers")
        {
            simdjson::dom::array array;
            if (field.value.get_array().get(array))
                error = "expected an array of layers";
            else
                for (Element const entry : array)
                {
                    EmoteLayer &layer = emote.layers.emplace_back();
                    if (error = readLayer(entry, layer); not error.empty())
                        break;
                }
        }
        else if (key == "contacts")
        {
            simdjson::dom::array array;
            if (field.value.get_array().get(array))
                error = "expected an array of contacts";
            else
                for (Element const entry : array)
                {
                    EmoteContact &contact = emote.contacts.emplace_back();
                    if (error = readContact(entry, contact); not error.empty())
                        break;
                }
        }
        else if (key == "comment")
            continue; // free text for whoever edits the file
        else
            error = "unknown key";
        if (error.empty() and (key == "start" or key == "span"))
            error = fraction(key == "start" ? emote.start : emote.span);
        if (error.empty() and key == "rate" and emote.rate <= 0.0f)
            error = "must be above 0";
        if (not error.empty())
            return std::format("key \"{}\": {}", key, error);
    }
    if (emote.name.empty())
        return "an emote needs a \"name\"";
    if (not builtin.empty())
    {
        if (not emote.file.empty() or not emote.clip.empty())
            return R"("builtin" replaces "file" and "clip")";
        emote.clip = builtin;
        return {};
    }
    if (emote.file.empty() or emote.clip.empty())
        return R"(an emote needs "file" and "clip" (or "builtin"))";
    return {};
}

} // namespace

std::expected<EmoteManifest, std::string> loadEmoteManifest(std::filesystem::path const &path)
{
    std::string const filename = path.filename().string();
    simdjson::dom::parser parser;
    Element document;
    if (auto const error = parser.load(path.string()).get(document))
        return std::unexpected(std::format("{}: {}", filename, simdjson::error_message(error)));
    simdjson::dom::array array;
    if (document["emotes"].get_array().get(array))
        return std::unexpected(std::format("{}: expected {{\"emotes\": [...]}}", filename));

    EmoteManifest manifest;
    size_t number = 0;
    for (Element const entry : array)
    {
        ++number;
        Emote emote;
        if (std::string const error = readEmote(entry, emote); not error.empty())
            manifest.errors.push_back(
                std::format(
                    "{}: emote {} ({}): {}",
                    filename,
                    number,
                    emote.name.empty() ? "unnamed" : emote.name,
                    error));
        else
            manifest.emotes.push_back(std::move(emote));
    }
    return manifest;
}

} // namespace grphx
