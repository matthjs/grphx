r"""Extract an animated skeleton and some of its clips from a glTF binary (Python 3).

The shared motion comes from two CC0 packs (see docs/THIRD_PARTY.md):

    python tools/extract_motion.py UAL1_Standard_RM.glb assets/motion/locomotion.glb \
        --leaves Head hand_l hand_r ball_l ball_r \
        --clips Idle_Loop Walk_Loop Jog_Fwd_Loop Sprint_Loop Jump_Start Jump_Land
    python tools/extract_motion.py UAL1_Standard_RM.glb assets/motion/emotes.glb \
        --leaves Head hand_l hand_r ball_l ball_r --clips Idle_Talking_Loop
    python tools/extract_motion.py Knight.glb assets/motion/strafe.glb \
        --leaves head hand.l hand.r toes.l toes.r \
        --clips Running_Strafe_Left Running_Strafe_Right

Only the bones from the root to the given leaves are kept; the mesh is dropped.
"""

import argparse
import json
import struct
from pathlib import Path


def extract(source, destination, leaves, clips):
    data = source.read_bytes()
    json_size = struct.unpack_from("<I", data, 12)[0]
    original = json.loads(data[20:20 + json_size])
    binary = data[28 + json_size:]
    output = {"asset": {"version": "2.0"}, "scenes": [{"nodes": []}], "scene": 0,
              "nodes": [], "animations": [], "accessors": [], "bufferViews": []}
    payload = bytearray()
    accessors = {}

    def copy_accessor(index):
        if index not in accessors:
            accessor = dict(original["accessors"][index])
            view = original["bufferViews"][accessor["bufferView"]]
            start = view.get("byteOffset", 0)
            output["bufferViews"].append(dict(view, byteOffset=len(payload)))
            payload.extend(binary[start:start + view["byteLength"]])
            payload.extend(bytes(-len(payload) % 4))
            accessor["bufferView"] = len(output["bufferViews"]) - 1
            accessors[index] = len(output["accessors"])
            output["accessors"].append(accessor)
        return accessors[index]

    nodes = original["nodes"]
    parents = {child: parent for parent, node in enumerate(nodes)
               for child in node.get("children", [])}
    retained = set()
    for index, node in enumerate(nodes):
        if node["name"] in leaves:
            while index not in retained:
                retained.add(index)
                if index not in parents:
                    break
                index = parents[index]
    remap = {old: new for new, old in enumerate(sorted(retained))}
    for index in sorted(retained):
        node = {k: v for k, v in nodes[index].items() if k != "children"}
        children = [remap[c] for c in nodes[index].get("children", []) if c in retained]
        if children:
            node["children"] = children
        if index not in parents:
            output["scenes"][0]["nodes"].append(remap[index])
        output["nodes"].append(node)

    for animation in original["animations"]:
        if animation["name"] not in clips:
            continue
        clip = {"name": animation["name"], "samplers": [], "channels": []}
        for channel in animation["channels"]:
            target = channel["target"]
            if target["node"] not in retained:
                continue
            sampler = animation["samplers"][channel["sampler"]]
            clip["channels"].append({"sampler": len(clip["samplers"]),
                                     "target": dict(target, node=remap[target["node"]])})
            clip["samplers"].append(dict(sampler, input=copy_accessor(sampler["input"]),
                                         output=copy_accessor(sampler["output"])))
        output["animations"].append(clip)
    if {a["name"] for a in output["animations"]} != clips:
        raise ValueError("Source is missing a required clip")
    output["buffers"] = [{"byteLength": len(payload)}]
    header = json.dumps(output, separators=(",", ":")).encode()
    header += b" " * (-len(header) % 4)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(struct.pack("<4sIIII", b"glTF", 2, 28 + len(header) + len(payload),
                                        len(header), 0x4E4F534A) + header
                            + struct.pack("<II", len(payload), 0x004E4942) + payload)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--leaves", nargs="+", required=True, help="bones to keep with ancestors")
    parser.add_argument("--clips", nargs="+", required=True, help="animations to keep")
    args = parser.parse_args()
    extract(args.source, args.destination, set(args.leaves), set(args.clips))
