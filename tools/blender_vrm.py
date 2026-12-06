"""Edit a VRM / glTF model in Blender without opening Blender: list what it contains, or apply a
list of edits (delete or join meshes, cut parts of a mesh by material, decimate, drop shape keys,
replace textures, or any Blender Python script) and export the result.

    python tools/blender_vrm.py model.vrm --list
    python tools/blender_vrm.py model.vrm out.private.vrm --ops edits.json
    python tools/blender_vrm.py model.vrm out.private.vrm --script my_edit.py

edits.json is a list of operations, applied in order:

    [
        {"op": "delete", "objects": ["Hat"]},
        {"op": "delete_material_faces", "objects": ["Body"], "materials": ["Socks"]},
        {"op": "join", "objects": ["Hair", "Hair_back"]},
        {"op": "decimate", "objects": ["Hair"], "ratio": 0.5},
        {"op": "delete_shape_keys", "objects": ["Face"], "keys": ["Extra_*"]},
        {"op": "replace_image", "image": "Hair_texture", "file": "hair_red.png"},
        {"op": "set_material_color", "materials": ["Hair"], "color": [1, 0.4, 0.4, 1]},
        {"op": "script", "file": "my_edit.py"}
    ]

Names accept shell wildcards ("Hair*"). File paths are relative to the edits file. A script runs
with `bpy` and `objects` (the imported objects by name) defined.

A .vrm export keeps the spring chains, so the breast and butt physics survive the edit; the tool
prints the chains it kept. A .glb export drops the VRM data, including them.

Needs Blender 4.2 or later with the VRM add-on ("VRM format" on extensions.blender.org, MIT). The
tool looks for Blender in BLENDER, on PATH, and in the usual install folders. For a change that
only needs to happen in the game (hide a mesh, recolour, swap a texture, scale a bone, tune hair),
prefer the model's override file, which leaves the model untouched (docs/engine/13-emotes-and-models.md).
"""

import argparse
import fnmatch
import glob
import json
import os
import shutil
import struct
import subprocess
import sys

try:
    import bpy  # present only when Blender runs this file
except ImportError:
    bpy = None


def read_gltf_json(path):
    """The JSON of a .glb / .vrm / .gltf file, or None."""
    with open(path, "rb") as stream:
        data = stream.read()
    if data[:4] != b"glTF":
        try:
            return json.loads(data)
        except ValueError:
            return None
    length, kind = struct.unpack_from("<II", data, 12)
    if kind != 0x4E4F534A:
        return None
    return json.loads(data[20:20 + length])


def chain_kind(text):
    """The kind of a spring chain, the same words the game uses: breast, butt, hair, cloth."""
    lower = text.lower()
    if any(word in lower for word in ("bust", "breast")):
        return "breast"
    if any(word in lower for word in ("jiggle", "glute", "buttock", "hip")):
        return "butt"
    if "hair" in lower:
        return "hair"
    return "cloth"


def spring_note(path):
    """What the export kept: the spring chains, so the breast and butt physics can be checked."""
    document = read_gltf_json(path) or {}
    extensions = document.get("extensions", {})
    nodes = document.get("nodes", [])

    def node_name(index):
        if 0 <= index < len(nodes):
            return nodes[index].get("name", "")
        return ""

    entries = []
    for chain in extensions.get("VRMC_springBone", {}).get("springs", []):
        joints = chain.get("joints", [])
        names = [node_name(joint.get("node", -1)) for joint in joints]
        entries.append((chain_kind(" ".join([chain.get("name", "")] + names)),
                        chain.get("name", "unnamed"), f"{len(joints)} joints"))
    for group in extensions.get("VRM", {}).get("secondaryAnimation", {}).get("boneGroups", []):
        bones = group.get("bones", [])
        names = [node_name(bone) for bone in bones]
        entries.append((chain_kind(" ".join([group.get("comment", "")] + names)),
                        group.get("comment", "unnamed"), f"{len(bones)} bones"))
    if not entries:
        return "no spring chains in the export: the physics are gone"
    order = {"breast": 0, "butt": 1, "hair": 2, "cloth": 3}
    entries.sort(key=lambda entry: order[entry[0]])
    text = "; ".join(f"{name} ({kind}, {detail})" for kind, name, detail in entries)
    return f"spring chains kept: {text}"


# --- Outside Blender: find it and run this file inside it ---------------------------------------

def find_blender():
    if os.environ.get("BLENDER"):
        return os.environ["BLENDER"]
    found = shutil.which("blender")
    if found:
        return found
    patterns = [
        r"C:\Program Files\Blender Foundation\Blender *\blender.exe",
        "/Applications/Blender.app/Contents/MacOS/Blender",
        "/usr/bin/blender",
        "/snap/bin/blender",
    ]
    for pattern in patterns:
        matches = sorted(glob.glob(pattern))
        if matches:
            return matches[-1]
    return None


def run_outside():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", help="the model to edit (.vrm, .glb, .gltf)")
    parser.add_argument("output", nargs="?", help="where to write the edited model")
    parser.add_argument("--list", action="store_true", help="list what the model contains")
    parser.add_argument("--ops", help="a JSON file with the edits to apply")
    parser.add_argument("--script", help="a Blender Python script to run on the model")
    parser.add_argument("--blender", help="the Blender executable")
    args = parser.parse_args()

    if not os.path.isfile(args.input):
        sys.exit(f"No such model: {args.input}")
    if not args.list and not args.output:
        sys.exit("Give an output file, or --list")
    if args.output and os.path.abspath(args.output) == os.path.abspath(args.input):
        sys.exit("Write the result to a new file, not over the model")
    if args.output and not (args.ops or args.script):
        sys.exit("Nothing to do: give --ops and/or --script")
    blender = args.blender or find_blender()
    if not blender:
        sys.exit("Blender not found: install Blender 4.2+ or set BLENDER to its executable")

    forwarded = [os.path.abspath(args.input)]
    if args.output:
        forwarded += ["--output", os.path.abspath(args.output)]
    if args.list:
        forwarded.append("--list")
    if args.ops:
        forwarded += ["--ops", os.path.abspath(args.ops)]
    if args.script:
        forwarded += ["--script", os.path.abspath(args.script)]
    command = [blender, "--background", "--python-exit-code", "1", "--python",
               os.path.abspath(__file__), "--"] + forwarded
    # The add-on otherwise asks for a licence confirmation that no dialog can answer in
    # background mode, so it aborts the import of models whose licence says alterations are
    # disallowed (the tool makes private models regardless).
    env = dict(os.environ)
    env["BLENDER_VRM_AUTOMATIC_LICENSE_CONFIRMATION"] = "true"
    result = subprocess.run(command, capture_output=True, text=True, errors="replace", env=env)
    # Blender's own chatter is noise; this script's lines start with "| ".
    for line in result.stdout.splitlines():
        if line.startswith("| "):
            print(line[2:])
    if result.returncode != 0:
        print(result.stdout[-3000:], file=sys.stderr)
        print(result.stderr[-3000:], file=sys.stderr)
        sys.exit(result.returncode)


# --- Inside Blender -----------------------------------------------------------------------------

def say(text=""):
    print(f"| {text}", flush=True)


class EditError(Exception):
    pass


def select(names, available, kind):
    """The available names matching any of `names` (wildcards allowed)."""
    chosen = []
    for pattern in names:
        matches = [name for name in available if fnmatch.fnmatchcase(name, pattern)]
        if not matches:
            raise EditError(f"no {kind} matches \"{pattern}\" (have: {', '.join(sorted(available))})")
        chosen += [name for name in matches if name not in chosen]
    return chosen


def mesh_objects():
    return {obj.name: obj for obj in bpy.data.objects if obj.type == "MESH"}


def import_model(path):
    extension = os.path.splitext(path)[1].lower()
    if extension == ".vrm":
        try:
            bpy.ops.import_scene.vrm(filepath=path)
        except AttributeError:
            raise EditError("the VRM add-on is not installed or enabled in Blender") from None
    else:
        bpy.ops.import_scene.gltf(filepath=path)


def export_model(path):
    extension = os.path.splitext(path)[1].lower()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    if extension == ".vrm":
        armatures = [obj for obj in bpy.data.objects if obj.type == "ARMATURE"]
        if not armatures:
            raise EditError("a VRM needs an armature")
        bpy.ops.object.select_all(action="DESELECT")
        bpy.context.view_layer.objects.active = armatures[0]
        result = bpy.ops.export_scene.vrm(filepath=path)
    else:
        result = bpy.ops.export_scene.gltf(filepath=path, export_format="GLB")
    if "FINISHED" not in result or not os.path.isfile(path):
        raise EditError(f"export to {path} failed")


def list_model():
    objects = mesh_objects()
    say(f"Meshes ({len(objects)}):")
    for name, obj in sorted(objects.items()):
        mesh = obj.data
        triangles = sum(len(polygon.vertices) - 2 for polygon in mesh.polygons)
        materials = [slot.material.name for slot in obj.material_slots if slot.material]
        keys = [key.name for key in mesh.shape_keys.key_blocks[1:]] if mesh.shape_keys else []
        say(f"  {name}: {len(mesh.vertices)} vertices, {triangles} triangles, "
            f"materials: {', '.join(materials) or 'none'}")
        if keys:
            shown = ", ".join(keys[:30]) + (f" ... ({len(keys) - 30} more)" if len(keys) > 30 else "")
            say(f"    {len(keys)} shape keys: {shown}")
    # Only the materials meshes use: the VRM add-on adds outline and helper materials of its own.
    used = sorted({slot.material.name for obj in objects.values() for slot in obj.material_slots
                   if slot.material})
    say(f"Materials ({len(used)}):")
    for material in (bpy.data.materials[name] for name in used):
        images = []
        if material.use_nodes:
            images = sorted({node.image.name for node in material.node_tree.nodes
                             if node.type == "TEX_IMAGE" and node.image})
        say(f"  {material.name}: images {', '.join(images) or 'none'}")
    images = [image for image in bpy.data.images if image.type == "IMAGE" and image.size[0] > 0]
    say(f"Images ({len(images)}):")
    for image in sorted(images, key=lambda i: i.name):
        say(f"  {image.name}: {image.size[0]}x{image.size[1]}")
    for obj in bpy.data.objects:
        if obj.type == "ARMATURE":
            say(f"Armature {obj.name}: {len(obj.data.bones)} bones")


def object_list(op, key="objects"):
    names = op.get(key)
    if not names:
        raise EditError(f"\"{op['op']}\" needs \"{key}\"")
    objects = mesh_objects()
    return [objects[name] for name in select(names, objects.keys(), "mesh")]


def op_delete(op, directory):
    for obj in object_list(op):
        bpy.data.objects.remove(obj, do_unlink=True)


def op_join(op, directory):
    objects = object_list(op)
    if len(objects) < 2:
        raise EditError("\"join\" needs at least two meshes")
    bpy.ops.object.select_all(action="DESELECT")
    for obj in objects:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = objects[0]
    bpy.ops.object.join()


def op_delete_material_faces(op, directory):
    wanted = set(select(op.get("materials", []), [m.name for m in bpy.data.materials], "material"))
    import bmesh
    for obj in object_list(op):
        slots = {index for index, slot in enumerate(obj.material_slots)
                 if slot.material and slot.material.name in wanted}
        mesh = bmesh.new()
        mesh.from_mesh(obj.data)
        faces = [face for face in mesh.faces if face.material_index in slots]
        bmesh.ops.delete(mesh, geom=faces, context="FACES")
        loose = [vertex for vertex in mesh.verts if not vertex.link_faces]
        bmesh.ops.delete(mesh, geom=loose, context="VERTS")
        mesh.to_mesh(obj.data)
        mesh.free()
        say(f"  {obj.name}: removed {len(faces)} faces")


def op_decimate(op, directory):
    ratio = float(op.get("ratio", 0.5))
    if not 0.0 < ratio < 1.0:
        raise EditError("\"ratio\" must be between 0 and 1")
    for obj in object_list(op):
        if obj.data.shape_keys:
            raise EditError(f"{obj.name} has shape keys, which decimating would destroy")
        modifier = obj.modifiers.new("Decimate", "DECIMATE")
        modifier.ratio = ratio
        bpy.context.view_layer.objects.active = obj
        bpy.ops.object.modifier_apply(modifier=modifier.name)


def op_delete_shape_keys(op, directory):
    for obj in object_list(op):
        keys = obj.data.shape_keys
        if not keys:
            continue
        names = [key.name for key in keys.key_blocks[1:]]
        for name in select(op.get("keys", []), names, f"shape key of {obj.name}"):
            obj.shape_key_remove(keys.key_blocks[name])


def op_replace_image(op, directory):
    names = select([op.get("image", "")], [image.name for image in bpy.data.images], "image")
    path = os.path.join(directory, op.get("file", ""))
    if not os.path.isfile(path):
        raise EditError(f"no such image file: {path}")
    for name in names:
        image = bpy.data.images[name]
        image.filepath = path
        image.reload()
        image.pack()


def op_set_material_color(op, directory):
    color = list(op.get("color", []))
    if len(color) == 3:
        color.append(1.0)
    if len(color) != 4:
        raise EditError("\"color\" must be [r, g, b] or [r, g, b, a]")
    for name in select(op.get("materials", []), [m.name for m in bpy.data.materials], "material"):
        material = bpy.data.materials[name]
        material.diffuse_color = color
        if material.use_nodes:
            for node in material.node_tree.nodes:
                if node.type == "BSDF_PRINCIPLED":
                    node.inputs["Base Color"].default_value = color
        # The VRM add-on keeps MToon's colour in its own settings.
        extension = getattr(material, "vrm_addon_extension", None)
        if extension is not None:
            try:
                extension.mtoon1.pbr_metallic_roughness.base_color_factor = color
            except AttributeError:
                pass


def run_script(path):
    if not os.path.isfile(path):
        raise EditError(f"no such script: {path}")
    with open(path, encoding="utf-8") as stream:
        code = compile(stream.read(), path, "exec")
    exec(code, {"bpy": bpy, "objects": dict(bpy.data.objects), "__file__": path})


def op_script(op, directory):
    run_script(os.path.join(directory, op.get("file", "")))


OPERATIONS = {
    "delete": op_delete,
    "join": op_join,
    "delete_material_faces": op_delete_material_faces,
    "decimate": op_decimate,
    "delete_shape_keys": op_delete_shape_keys,
    "replace_image": op_replace_image,
    "set_material_color": op_set_material_color,
    "script": op_script,
}


def run_inside():
    argv = sys.argv[sys.argv.index("--") + 1:]
    parser = argparse.ArgumentParser()
    parser.add_argument("input")
    parser.add_argument("--output")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--ops")
    parser.add_argument("--script")
    args = parser.parse_args(argv)

    # Start from an empty scene. (Factory settings would also unload the VRM add-on.)
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    # Belt and braces: the env var set by the caller, in case this file is run directly.
    os.environ["BLENDER_VRM_AUTOMATIC_LICENSE_CONFIRMATION"] = "true"
    try:
        import_model(args.input)
        if args.ops:
            with open(args.ops, encoding="utf-8") as stream:
                ops = json.load(stream)
            if not isinstance(ops, list):
                raise EditError("the edits file must hold a list of operations")
            for number, op in enumerate(ops, 1):
                name = op.get("op") if isinstance(op, dict) else None
                if name not in OPERATIONS:
                    raise EditError(f"edit {number}: unknown op {name!r} "
                                    f"(have: {', '.join(OPERATIONS)})")
                say(f"Edit {number}: {name}")
                try:
                    OPERATIONS[name](op, os.path.dirname(args.ops))
                except EditError as error:
                    raise EditError(f"edit {number} ({name}): {error}") from None
        if args.script:
            say(f"Script {os.path.basename(args.script)}")
            run_script(args.script)
        if args.list:
            list_model()
        if args.output:
            export_model(args.output)
            say(f"Wrote {args.output}")
            if os.path.splitext(args.output)[1].lower() == ".vrm":
                say(spring_note(args.output))
            else:
                say("note: a .glb export drops the VRM data (spring chains, colliders, "
                    "expressions); the physics are gone")
    except EditError as error:
        say(f"Error: {error}")
        sys.exit(1)


if __name__ == "__main__":
    if bpy is None:
        run_outside()
    else:
        run_inside()
