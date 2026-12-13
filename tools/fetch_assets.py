"""Download the CC0 Poly Haven models and textures listed in assets/polyhaven.json."""

import hashlib
import json
from pathlib import Path
import sys
import urllib.request

API = "https://api.polyhaven.com/files/"
ROOT = Path(__file__).resolve().parent.parent
HEADERS = {"User-Agent": "grphx-asset-fetch"}


def fetch(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=60) as reply:
        return reply.read()


def download(entry, target):
    """Writes one file unless an intact copy is already there."""
    if target.exists() and hashlib.md5(target.read_bytes()).hexdigest() == entry["md5"]:
        return False
    data = fetch(entry["url"])
    if hashlib.md5(data).hexdigest() != entry["md5"]:
        raise RuntimeError(f"Checksum mismatch for {entry['url']}")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    return True


def main():
    manifest = json.loads((ROOT / "assets" / "polyhaven.json").read_text())
    resolution = manifest["resolution"]
    out = ROOT / "assets" / "downloaded" / "polyhaven"
    for model in manifest["models"]:
        files = json.loads(fetch(API + model))
        gltf = files["gltf"][resolution]["gltf"]
        folder = out / model
        fetched = download(gltf, folder / f"{model}.gltf")
        for relative, entry in gltf.get("include", {}).items():
            fetched |= download(entry, folder / relative)
        # Cut-out foliage keeps its alpha in separate maps the glTF does not name: fetch them
        # next to the textures ("<name>_alpha_<res>.jpg"), where the game looks for them.
        for kind, maps in files.items():
            if kind.lower().endswith("alpha") and resolution in maps:
                entry = maps[resolution]["jpg"]
                fetched |= download(entry, folder / "textures" / entry["url"].rsplit("/", 1)[1])
        print(f"{model}: {'downloaded' if fetched else 'up to date'}")
    # Tiling textures: colour, OpenGL normals and packed occlusion / roughness / metallic.
    for texture in manifest.get("textures", []):
        files = json.loads(fetch(API + texture))
        fetched = False
        for kind, name in (("Diffuse", "diff"), ("nor_gl", "nor_gl"), ("arm", "arm")):
            entry = files[kind][manifest["textureResolution"]]["jpg"]
            fetched |= download(entry, out / texture / f"{name}.jpg")
        print(f"{texture}: {'downloaded' if fetched else 'up to date'}")
    print(f"Assets in {out}")


if __name__ == "__main__":
    sys.exit(main())
