"""Compare two release builds with matched inputs. Pass game options after --."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import subprocess
import sys


def metrics(times):
    ordered = sorted(times)
    return {
        "frames": len(times),
        "fps": 1000 / statistics.mean(times),
        "median_ms": statistics.median(times),
        "p95_ms": ordered[math.ceil(0.95 * len(times)) - 1],
        "p99_ms": ordered[math.ceil(0.99 * len(times)) - 1],
        "max_ms": ordered[-1],
        "over_16_67_ms": sum(t > 1000 / 60 for t in times),
    }


def run(binary, prefix, options):
    args = [str(binary), *options, "--frame-log", str(prefix.with_suffix(".csv"))]
    log = prefix.with_suffix(".log")
    with log.open("w") as stream:
        subprocess.run(args, stdout=stream, stderr=subprocess.STDOUT, timeout=60, check=True)
    text = log.read_text(errors="replace")
    if "[error]" in text or "[fatal]" in text:
        raise RuntimeError(f"Game error in {log}")
    # Image count can change with the optimization. Extent and presentation mode must match.
    config = re.findall(r"Swapchain (\d+x\d+, present mode \d+)", text)
    # Older builds first created a FIFO swapchain and switched modes before frame one.
    if not config or len({item.split(",")[0] for item in config}) != 1:
        raise RuntimeError(f"Missing or changing swapchain extent in {log}")
    upscale = re.findall(r"MetalFX: ready: (.+)", text)
    with prefix.with_suffix(".csv").open() as stream:
        rows = list(csv.DictReader(stream))
    gpu = re.search(r"GPU: (.+)", text)
    return rows, (gpu.group(1) if gpu else None, config[-1], upscale[-1] if upscale else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--frames", type=int, default=600)
    parser.add_argument("--warmup", type=int, default=60)
    parser.add_argument("--pairs", type=int, default=2)
    argv = sys.argv[1:]
    split = argv.index("--") if "--" in argv else len(argv)
    args = parser.parse_args(argv[:split])
    extra = argv[split + 1:]
    if args.pairs < 1 or args.warmup < 2 or args.frames <= args.warmup + 4:
        parser.error("Provide at least one pair, two warmup frames and five more frames")
    if {"--frames", "--frame-log", "--fixed-timestep", "--no-vsync"}.intersection(extra):
        parser.error("The benchmark controls frame count, logging, timestep and VSync")
    options = ["--frames", str(args.frames), "--fixed-timestep", "--no-vsync", *extra]
    builds = {"before": args.before.resolve(), "after": args.after.resolve()}
    args.output.mkdir(parents=True, exist_ok=False)
    info = {"options": options, "warmup": args.warmup, "pairs": args.pairs,
            "binaries": {k: [str(v), hashlib.sha256(v.read_bytes()).hexdigest()]
                         for k, v in builds.items()}}
    (args.output / "inputs.json").write_text(json.dumps(info, indent=2))
    samples = {key: [] for key in builds}
    results = []
    reference = None
    for pair in range(args.pairs):
        for key in (reversed(builds) if pair % 2 else builds):
            prefix = args.output / f"{pair + 1}-{key}"
            rows, config = run(builds[key], prefix, options)
            if reference is None:
                reference = config
            if config != reference or len(rows) != args.frames:
                raise RuntimeError(f"Unmatched run {prefix}: {config}, {len(rows)} frames")
            # Exclude shader startup and the final diagnostic timestamp frames.
            measured = rows[args.warmup:-4]
            if "--hidden" not in extra and "--offscreen" not in extra:
                if any(row.get("occluded") == "1" for row in measured):
                    raise RuntimeError(f"Window occluded during {prefix}")
            times = [float(row["raw_ms"]) for row in measured]
            if any(not math.isfinite(t) or t <= 0 for t in times):
                raise RuntimeError(f"Invalid frame time in {prefix}")
            samples[key].extend(times)
            results.append({"run": prefix.name, **metrics(times)})
    for key, times in samples.items():
        results.append({"run": key, **metrics(times)})
    with (args.output / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=results[0])
        writer.writeheader()
        writer.writerows(results)
    for result in results[-2:]:
        print("{run}: {fps:.2f} FPS, p99 {p99_ms:.2f} ms, max {max_ms:.2f} ms".format(**result))


if __name__ == "__main__":
    main()
