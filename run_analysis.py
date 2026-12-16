"""Run numerical analyses on a reviewed measurement bundle in a new directory."""

import os

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

from datetime import datetime
from pathlib import Path
import argparse
import json
import sys
from src import conditional_growth, inputs, models, spatial_summary, transitions, verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data"),
        help="Directory containing sha256.json and the reviewed measurements",
    )
    parser.add_argument(
        "--out",
        type=Path,
        help="New results directory. Existing directories are never overwritten.",
    )
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without -O so numerical checks are enabled.")
    if not (args.data / "sha256.json").is_file():
        parser.error(
            "Study bundle required. For synthetic tests run python -m unittest discover -s tests -v"
        )
    out = args.out or Path("outputs") / datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
    if out.exists():
        parser.error("Please supply an unused output directory.")
    d = inputs.load(args.data)
    out.mkdir(parents=True, exist_ok=False)
    print("Output directory", out, flush=True)
    transitions.run(d, args.data, out)
    conditional_growth.run(d, out)
    d = models.run(d, out)
    spatial_summary.run(d, args.data, out)
    report = verify.check(d, out)
    report["python"] = sys.version.split()[0]
    report["input_sha256"] = json.loads(
        (args.data / "sha256.json").read_text(encoding="utf-8")
    )
    (out / "validation.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(
        "Completed",
        report["fruits"],
        "fruits and",
        report["observations"],
        "observations",
    )


if __name__ == "__main__":
    main()
