r"""Generate an emote from a text description with a local text-to-motion model (Python 3).

    python tools/generate_motion.py "a person waves with the right hand" --name Wave
    python tools/generate_motion.py "a person does a little dance" --name Dance --seconds 6         --samples 3

Each sample is written to assets/motion/<name>[ <n>].private.glb, and every clip of a .private.
motion file is an emote in the game (no manifest entry needed while trying them out). Look at it
with --contact-sheet, check it with --check-emote, and keep the best (see
docs/engine/13-emotes-and-models.md).

The model is MoMask (MIT licence, https://github.com/EricGuo5513/momask-codes), installed outside
this repository by tools/setup_momask.sh (or point --momask at a checkout). It writes
BVH files, which tools/motion_to_glb.py converts. It was trained on HumanML3D (from AMASS, whose
licence is for research), so its output stays in .private. files unless you have cleared it.

Prompts work best in the training data's style: "a person ..." with plain verbs, one action or a
short sequence. Generation is random: make several samples and pick one.
"""

import argparse
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
FPS = 20  # MoMask's frame rate
MAX_FRAMES = 196  # its longest motion (9.8 s)

# Runs MoMask's generator without its stick-figure videos (they need ffmpeg and take long), and
# with what its code still needs from NumPy 1.
RUNNER = r"""
import runpy, sys, types
import numpy
legacy = types.ModuleType("numpy.core.umath_tests")
legacy.inner1d = lambda a, b: numpy.einsum("...i,...i->...", a, b)
legacy.matrix_multiply = numpy.matmul
sys.modules["numpy.core.umath_tests"] = legacy
for name, alias in (("float", float), ("int", int), ("bool", bool), ("object", object)):
    if not hasattr(numpy, name):  # removed in NumPy 2
        setattr(numpy, name, alias)
sys.path.insert(0, ".")
import utils.plot_script
utils.plot_script.plot_3d_motion = lambda *args, **kwargs: None
sys.argv = ["gen_t2m.py"] + sys.argv[1:]
runpy.run_path("gen_t2m.py", run_name="__main__")
"""


def momask_python(momask):
    venv = momask / ".venv"
    for candidate in (venv / "Scripts" / "python.exe", venv / "bin" / "python"):
        if candidate.exists():
            return candidate
    raise SystemExit(f"No Python environment in {momask / '.venv'}: set up MoMask first "
                     "(docs/engine/13-emotes-and-models.md)")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("prompt", help='what the character does, e.g. "a person bows"')
    parser.add_argument("--name", required=True, help="emote (clip) name, e.g. Bow")
    parser.add_argument("--seconds", type=float, help="length (default: the model chooses)")
    parser.add_argument("--samples", type=int, default=1, help="how many variations to make")
    parser.add_argument("--seed", type=int, default=10107, help="change it for other results")
    parser.add_argument("--no-foot-ik", action="store_true",
                        help="use the raw motion instead of the version with planted feet")
    parser.add_argument("--momask", type=Path,
                        default=Path(os.environ.get("GRPHX_MOMASK", "C:/dev/momask")),
                        help="the MoMask checkout (or set GRPHX_MOMASK)")
    parser.add_argument("--out", type=Path, default=REPO / "assets" / "motion",
                        help="folder for the .private.glb files")
    args = parser.parse_args()

    momask = args.momask.resolve()
    if not (momask / "gen_t2m.py").exists():
        raise SystemExit(f"MoMask is not at {momask} (use --momask or GRPHX_MOMASK)")
    tag = "grphx_" + re.sub(r"[^A-Za-z0-9]+", "_", args.name).strip("_").lower()
    command = [str(momask_python(momask)), "-c", RUNNER, "--gpu_id", "0", "--ext", tag,
               "--text_prompt", args.prompt, "--repeat_times", str(args.samples),
               "--seed", str(args.seed)]
    if args.seconds:
        frames = min(MAX_FRAMES, max(4, int(round(args.seconds * FPS / 4)) * 4))
        command += ["--motion_length", str(frames)]
    shutil.rmtree(momask / "generation" / tag, ignore_errors=True)  # no samples of earlier runs
    print(f"Generating {args.samples} sample(s) of \"{args.prompt}\" ...", flush=True)
    result = subprocess.run(command, cwd=momask)
    if result.returncode != 0:
        raise SystemExit(f"MoMask failed (exit code {result.returncode})")

    suffix = ".bvh" if args.no_foot_ik else "_ik.bvh"
    found = sorted(p for p in (momask / "generation" / tag / "animations").rglob(f"*{suffix}")
                   if args.no_foot_ik is False or not p.name.endswith("_ik.bvh"))
    if not found:
        raise SystemExit(f"MoMask wrote no {suffix} files under generation/{tag}")
    converter = Path(__file__).resolve().parent / "motion_to_glb.py"
    stem = re.sub(r"[^A-Za-z0-9]+", "_", args.name).strip("_").lower()
    for index, bvh in enumerate(found, start=1):
        name = args.name if len(found) == 1 else f"{args.name} {index}"
        file = f"{stem}.private.glb" if len(found) == 1 else f"{stem}_{index}.private.glb"
        subprocess.run([sys.executable, str(converter), str(bvh), str(args.out / file),
                        "--name", name], check=True)
    print("Next: look at it with  grphx --emote \"%s\" --contact-sheet sheet.png  and check it with"
          "  grphx --check-emote \"%s\"" % (args.name, args.name))


if __name__ == "__main__":
    main()
