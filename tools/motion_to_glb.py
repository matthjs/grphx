r"""Convert motion from other tools into a glTF binary the game bakes emotes from (Python 3).

Reads:
  .bvh   Biovision hierarchy: what most motion tools and libraries export (CMU mocap, Rokoko,
         Cascadeur, text-to-motion models such as MoMask). Mixamo, VRoid and Blender bone names are
         recognised by the game; others can be renamed with --rename.
  .npz   SMPL / SMPL-H / SMPL-X parameters (AMASS and most motion generation models): "poses"
         (or "body_pose" with "global_orient") as axis-angle per joint, and "trans". The 22 body
         joints are used; hands and face are dropped.

    python tools/motion_to_glb.py wave.bvh assets/motion/wave.private.glb --name Wave
    python tools/motion_to_glb.py dance.npz assets/motion/dance.private.glb --up z --fps 30

The skeleton keeps its rest pose (a T-pose is fine: the game's retarget bends it into its own),
proportions and facing; the game measures all three. Only the root moves; root motion is
dropped when the game bakes the clip in place.
"""

import argparse
import json
import math
import re
import struct
from pathlib import Path


# --- small quaternion helpers (x, y, z, w) ---

def quat_multiply(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz)


def quat_axis_angle(axis, degrees):
    half = math.radians(degrees) * 0.5
    s = math.sin(half)
    return (axis[0] * s, axis[1] * s, axis[2] * s, math.cos(half))


def quat_from_rotation_vector(vector):
    angle = math.sqrt(sum(c * c for c in vector))
    if angle < 1e-9:
        return (0.0, 0.0, 0.0, 1.0)
    s = math.sin(angle * 0.5) / angle
    return (vector[0] * s, vector[1] * s, vector[2] * s, math.cos(angle * 0.5))


def rotate(q, v):
    qv = (v[0], v[1], v[2], 0.0)
    conjugate = (-q[0], -q[1], -q[2], q[3])
    r = quat_multiply(quat_multiply(q, qv), conjugate)
    return (r[0], r[1], r[2])


def continuous(rotations):
    """Flips quaternions onto the same hemisphere as the previous one, so interpolation is short."""
    result = []
    for q in rotations:
        if result and sum(a * b for a, b in zip(result[-1], q)) < 0.0:
            q = tuple(-c for c in q)
        result.append(q)
    return result


# Turns a Z-up skeleton into the Y-up one glTF expects.
Z_UP_TO_Y_UP = quat_axis_angle((1.0, 0.0, 0.0), -90.0)


# --- readers: each returns joints [(name, parent index, offset)], fps, and per-frame
# rotations [frame][joint] plus root translations [frame] ---

def read_bvh(path):
    tokens = path.read_text(encoding="utf-8", errors="replace").split()
    position = 0

    def take():
        nonlocal position
        position += 1
        return tokens[position - 1]

    joints = []  # (name, parent, offset)
    channels = []  # per joint: list of channel names
    stack = []
    if take().upper() != "HIERARCHY":
        raise ValueError(f"{path} is not a BVH file")
    while True:
        token = take()
        upper = token.upper()
        if upper in ("ROOT", "JOINT"):
            name = take()
            joints.append([name, stack[-1] if stack else -1, (0.0, 0.0, 0.0)])
            channels.append([])
            stack.append(len(joints) - 1)
        elif upper == "END":  # End Site: a leaf that gives the last bone its direction
            take()  # "Site"
            parent = stack[-1]
            joints.append([joints[parent][0] + "_end", parent, (0.0, 0.0, 0.0)])
            channels.append([])
            stack.append(len(joints) - 1)
        elif upper == "OFFSET":
            joints[stack[-1]][2] = (float(take()), float(take()), float(take()))
        elif upper == "CHANNELS":
            count = int(take())
            channels[stack[-1]] = [take().lower() for _ in range(count)]
        elif token == "}":
            stack.pop()
        elif upper == "MOTION":
            break
        elif token == "{":
            continue
        else:
            raise ValueError(f"{path}: unexpected '{token}' in the hierarchy")
    take()  # "Frames:"
    frames = int(take())
    take()  # "Frame"
    take()  # "Time:"
    frame_time = float(take())
    values = [float(v) for v in tokens[position:]]
    per_frame = sum(len(c) for c in channels)
    if len(values) < frames * per_frame:
        raise ValueError(f"{path}: the motion data is shorter than {frames} frames")

    axes = {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0), "z": (0.0, 0.0, 1.0)}
    rotations, translations = [], []
    for frame in range(frames):
        cursor = frame * per_frame
        frame_rotations = []
        root_translation = None
        for index, joint_channels in enumerate(channels):
            rotation = (0.0, 0.0, 0.0, 1.0)
            moved = [0.0, 0.0, 0.0]
            for channel in joint_channels:
                value = values[cursor]
                cursor += 1
                if channel.endswith("rotation"):  # intrinsic, in the order listed
                    rotation = quat_multiply(rotation, quat_axis_angle(axes[channel[0]], value))
                elif channel.endswith("position"):
                    moved["xyz".index(channel[0])] = value
            frame_rotations.append(rotation)
            if index == 0:
                root_translation = tuple(moved) if any(
                    c.endswith("position") for c in joint_channels) else joints[0][2]
        rotations.append(frame_rotations)
        translations.append(root_translation)
    # The root's OFFSET is often meaningless when its position is animated (some exporters put
    # the hips below the origin). The game measures the hips' height in the rest pose, so stand
    # the rest skeleton on the ground: its lowest joint at height 0, under the first frame.
    if any(c.endswith("position") for c in channels[0]) and translations:
        heights = [0.0] * len(joints)
        for index, (_, parent, offset) in enumerate(joints):
            heights[index] = offset[1] + (heights[parent] if parent >= 0 else 0.0)
        lowest = min(height - heights[0] for height in heights)
        first = translations[0]
        joints[0][2] = (first[0], -lowest, first[2])
    return [tuple(j) for j in joints], 1.0 / frame_time, rotations, translations


# SMPL's 22 body joints: name in the game's (VRM) naming, parent, and rest position in metres
# (an average adult, Y-up, facing +Z, the character's left at +X).
SMPL_BODY = [
    ("hips", -1, (0.0, 0.93, 0.0)),
    ("leftUpperLeg", 0, (0.06, 0.84, 0.0)),
    ("rightUpperLeg", 0, (-0.06, 0.84, 0.0)),
    ("spine", 0, (0.0, 1.04, -0.01)),
    ("leftLowerLeg", 1, (0.10, 0.46, 0.0)),
    ("rightLowerLeg", 2, (-0.10, 0.46, 0.0)),
    ("chest", 3, (0.0, 1.17, 0.01)),
    ("leftFoot", 4, (0.09, 0.07, -0.04)),
    ("rightFoot", 5, (-0.09, 0.07, -0.04)),
    ("upperChest", 6, (0.0, 1.22, 0.02)),
    ("leftToes", 7, (0.11, 0.02, 0.08)),
    ("rightToes", 8, (-0.11, 0.02, 0.08)),
    ("neck", 9, (0.0, 1.44, -0.01)),
    ("leftShoulder", 9, (0.08, 1.36, 0.0)),
    ("rightShoulder", 9, (-0.08, 1.36, 0.0)),
    ("head", 12, (0.0, 1.53, 0.03)),
    ("leftUpperArm", 13, (0.19, 1.39, -0.01)),
    ("rightUpperArm", 14, (-0.19, 1.39, -0.01)),
    ("leftLowerArm", 16, (0.45, 1.38, -0.03)),
    ("rightLowerArm", 17, (-0.45, 1.38, -0.03)),
    ("leftHand", 18, (0.71, 1.39, -0.02)),
    ("rightHand", 19, (-0.71, 1.39, -0.02)),
]


def read_smpl(path, fps, z_up):
    import numpy  # only needed for this format

    data = numpy.load(path, allow_pickle=True)
    if "poses" in data:
        poses = numpy.asarray(data["poses"], dtype=float)
    elif "body_pose" in data and "global_orient" in data:
        poses = numpy.concatenate([numpy.asarray(data["global_orient"], dtype=float).reshape(-1, 3),
                                   numpy.asarray(data["body_pose"], dtype=float)
                                   .reshape(len(data["global_orient"]), -1)], axis=1)
    else:
        raise ValueError(f"{path} has no 'poses' (or 'global_orient' and 'body_pose')")
    poses = poses.reshape(len(poses), -1)
    if poses.shape[1] < 66:
        raise ValueError(f"{path}: expected at least 22 joints of axis-angle (66 values)")
    trans = (numpy.asarray(data["trans"], dtype=float) if "trans" in data
             else numpy.zeros((len(poses), 3)))
    for key in ("mocap_framerate", "mocap_frame_rate", "fps", "frame_rate"):
        if fps is None and key in data:
            fps = float(data[key])
    joints = []
    for name, parent, rest in SMPL_BODY:
        parent_rest = SMPL_BODY[parent][2] if parent >= 0 else (0.0, 0.0, 0.0)
        joints.append((name, parent, tuple(r - p for r, p in zip(rest, parent_rest))))
    rotations = [[quat_from_rotation_vector(poses[frame, 3 * j:3 * j + 3]) for j in range(22)]
                 for frame in range(len(poses))]
    moves = [tuple(float(c) for c in trans[frame]) for frame in range(len(poses))]
    # The skeleton itself is Y-up; only its placement in the world (root rotation and "trans")
    # may be Z-up. The hips rest above the root's pivot either way.
    if z_up:
        rotations, moves = z_up_to_y_up(rotations, moves)
    hips = SMPL_BODY[0][2]
    translations = [tuple(hips[k] + move[k] for k in range(3)) for move in moves]
    return joints, fps or 30.0, rotations, translations


# --- writer ---

def z_up_to_y_up(rotations, translations):
    """Turns the root's world rotation and position from Z-up into Y-up."""
    rotations = [[quat_multiply(Z_UP_TO_Y_UP, frame[0])] + frame[1:] for frame in rotations]
    return rotations, [rotate(Z_UP_TO_Y_UP, t) for t in translations]


def write_glb(destination, joints, fps, rotations, translations, clip_name):
    frames = len(rotations)
    if frames == 0:
        raise ValueError("the motion has no frames")

    payload = bytearray()
    buffer_views, accessors = [], []

    def add_accessor(values, kind, with_bounds=False):
        size = {"SCALAR": 1, "VEC3": 3, "VEC4": 4}[kind]
        flat = [float(c) for v in values for c in (v if size > 1 else (v,))]
        buffer_views.append({"buffer": 0, "byteOffset": len(payload), "byteLength": 4 * len(flat)})
        payload.extend(struct.pack(f"<{len(flat)}f", *flat))
        accessor = {"bufferView": len(buffer_views) - 1, "componentType": 5126,
                    "count": len(values), "type": kind}
        if with_bounds:
            accessor["min"] = [min(values)]
            accessor["max"] = [max(values)]
        accessors.append(accessor)
        return len(accessors) - 1

    nodes = []
    for index, (name, parent, offset) in enumerate(joints):
        node = {"name": name, "translation": list(offset)}
        children = [child for child, joint in enumerate(joints) if joint[1] == index]
        if children:
            node["children"] = children
        nodes.append(node)
    times = add_accessor([frame / fps for frame in range(frames)], "SCALAR", True)
    samplers, channels = [], []
    for index, (name, _, _) in enumerate(joints):
        track = (continuous([frame[index] for frame in rotations])
                 if index < len(rotations[0]) else None)
        if track is None or all(abs(q[3]) > 0.999999 for q in track) and name.endswith("_end"):
            continue
        samplers.append({"input": times, "output": add_accessor(track, "VEC4")})
        channels.append({"sampler": len(samplers) - 1,
                         "target": {"node": index, "path": "rotation"}})
    samplers.append({"input": times, "output": add_accessor(translations, "VEC3")})
    channels.append({"sampler": len(samplers) - 1, "target": {"node": 0, "path": "translation"}})

    document = {
        "asset": {"version": "2.0", "generator": "grphx motion_to_glb.py"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": nodes,
        "animations": [{"name": clip_name, "samplers": samplers, "channels": channels}],
        "accessors": accessors,
        "bufferViews": buffer_views,
        "buffers": [{"byteLength": len(payload)}],
    }
    header = json.dumps(document, separators=(",", ":")).encode()
    header += b" " * (-len(header) % 4)
    payload.extend(bytes(-len(payload) % 4))
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(struct.pack("<4sIIII", b"glTF", 2, 28 + len(header) + len(payload),
                                        len(header), 0x4E4F534A) + header
                            + struct.pack("<II", len(payload), 0x004E4942) + payload)
    print(f"{destination}: clip {clip_name}, {frames} frames at {fps:g} fps "
          f"({frames / fps:.2f} s), {len(joints)} bones")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path, help=".bvh or .npz")
    parser.add_argument("destination", type=Path,
                        help=".glb (name it .private.glb to keep it local)")
    parser.add_argument("--name", help="clip name (default: the source's file name)")
    parser.add_argument("--up", choices=("y", "z"), help="the source's up axis "
                        "(default: y for BVH, z for SMPL .npz, as AMASS stores it)")
    parser.add_argument("--fps", type=float, help="frame rate, when the source does not say")
    parser.add_argument("--rename", nargs="*", default=[], metavar="FROM=TO",
                        help="rename bones, e.g. LThigh=leftUpperLeg (regular expressions)")
    parser.add_argument("--start", type=float, default=0.0, help="seconds to skip at the start")
    parser.add_argument("--end", type=float, help="seconds into the source to stop at")
    args = parser.parse_args()

    suffix = args.source.suffix.lower()
    if suffix == ".bvh":
        joints, fps, rotations, translations = read_bvh(args.source)
        if args.up == "z":  # the whole skeleton is Z-up: turn its rest offset as well
            rotations, translations = z_up_to_y_up(rotations, translations)
            name, parent, offset = joints[0]
            joints[0] = (name, parent, rotate(Z_UP_TO_Y_UP, offset))
    elif suffix == ".npz":
        joints, fps, rotations, translations = read_smpl(
            args.source, args.fps, (args.up or "z") == "z")
    else:
        parser.error("the source must be a .bvh or an .npz file")
    if args.fps and suffix == ".bvh":
        fps = args.fps
    for rule in args.rename:
        pattern, _, replacement = rule.partition("=")
        joints = [(re.sub(f"^{pattern}$", replacement, name), parent, offset)
                  for name, parent, offset in joints]
    first = max(0, int(round(args.start * fps)))
    last = len(rotations)
    if args.end is not None:
        last = min(last, int(round(args.end * fps)) + 1)
    rotations, translations = rotations[first:last], translations[first:last]
    write_glb(args.destination, joints, fps, rotations, translations,
              args.name or args.source.stem.split(".")[0])


if __name__ == "__main__":
    main()
