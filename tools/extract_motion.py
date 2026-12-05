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

To see what a pack offers first, list its clips with their lengths, and its bones:

    python tools/extract_motion.py UAL1_Standard_RM.glb --list
"""

import argparse
import json
import struct
from pathlib import Path


def read_glb(source):
    data = source.read_bytes()
    if data[:4] != b"glTF":
        raise ValueError(f"{source} is not a binary glTF (.glb)")
    json_size = struct.unpack_from("<I", data, 12)[0]
    return json.loads(data[20:20 + json_size]), data[28 + json_size:]


def list_contents(source):
    original, _ = read_glb(source)
    accessors = original.get("accessors", [])
    animations = original.get("animations", [])
    print(f"{len(animations)} clips:")
    for animation in sorted(animations, key=lambda a: a["name"]):
        length = max((accessors[sampler["input"]].get("max", [0.0])[0]
                      for sampler in animation["samplers"]), default=0.0)
        print(f"  {animation['name']:<32} {length:6.2f} s")
    names = [node.get("name", "") for node in original.get("nodes", [])]
    print(f"{len(names)} nodes: {' '.join(names)}")


def extract(source, destination, leaves, clips):
    original, binary = read_glb(source)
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
    missing = clips - {a["name"] for a in output["animations"]}
    if missing:
        raise ValueError(f"Source has no clip {', '.join(sorted(missing))} (see --list)")
    output["buffers"] = [{"byteLength": len(payload)}]
    header = json.dumps(output, separators=(",", ":")).encode()
    header += b" " * (-len(header) % 4)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(struct.pack("<4sIIII", b"glTF", 2, 28 + len(header) + len(payload),
                                        len(header), 0x4E4F534A) + header
                            + struct.pack("<II", len(payload), 0x004E4942) + payload)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path, nargs="?")
    parser.add_argument("--list", action="store_true", help="print the clips and bones, then stop")
    parser.add_argument("--leaves", nargs="+", help="bones to keep with ancestors")
    parser.add_argument("--clips", nargs="+", help="animations to keep")
    args = parser.parse_args()
    if args.list:
        list_contents(args.source)
    elif not (args.destination and args.leaves and args.clips):
        parser.error("extracting needs a destination, --leaves and --clips (or use --list)")
    else:
        extract(args.source, args.destination, set(args.leaves), set(args.clips))
