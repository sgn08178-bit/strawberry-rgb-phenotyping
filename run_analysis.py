"""Reproduce the manuscript analyses in a new, isolated output directory."""

import argparse, hashlib, json, subprocess, sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    if not __debug__:
        raise RuntimeError("Do not disable validation with -O")
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--fit-python",
        help="Optional independent RAF fit check (Python 3.13, see requirements-fit.txt)",
    )
    args = parser.parse_args()
    inputs = ROOT / "data"
    if not (inputs / "sha256.json").is_file():
        parser.error("The study input bundle is required. See README.md for data access.")
    manifest = json.loads((inputs / "sha256.json").read_text(encoding="utf-8"))
    for name, expected in manifest.items():
        if hashlib.sha256((inputs / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Changed input: {name}")
    out = ROOT / "outputs" / datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    print(out, flush=True)

    def run(script, *params, python=sys.executable):
        print(script, flush=True)
        with (out / "run.log").open("a", encoding="utf-8") as log:
            print(script, file=log, flush=True)
            status = subprocess.run(
                [python, "-B", "-X", "utf8", ROOT / script, *params],
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        if status.returncode:
            raise RuntimeError((out / "run.log").read_text(encoding="utf-8")[-1200:])

    run("src/transitions.py", out)
    run("src/growth_24h.py", "availability", out)
    run("src/growth_24h.py", "compare", out)
    run("src/conditional_growth.py", out)
    if args.fit_python:
        run("src/representative.py", out)
        run("src/trajectories.py", out, python=args.fit_python)
    run("src/alignment.py", out)
    run("src/spatial_summary.py", out)
    run("src/verify.py", out)
    print("PASS", out / "validation.json")


if __name__ == "__main__":
    main()
