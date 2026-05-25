#!/usr/bin/env python3
"""Compare Python/Kornia and C++/CUDA PLAS low-pass target generation."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch


REPO_ROOT = Path(__file__).resolve().parents[2]
PLAS_PYTHON_ROOT = REPO_ROOT / "PLAS"

from plas_paths import add_bin_dir_argument  # pylint: disable=wrong-import-position


def generate_trace_input(side: int, channels: int) -> np.ndarray:
    values = np.empty((channels, side, side), dtype=np.float32)
    for channel in range(channels):
        for y in range(side):
            for x in range(side):
                values[channel, y, x] = (channel * 1000 + y * side + x) / 17.0
    return values


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--side", type=int, default=8)
    parser.add_argument("--channels", type=int, default=3)
    parser.add_argument("--filter-x", type=int, default=3)
    parser.add_argument("--filter-y", type=int, default=5)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--atol", type=float, default=2.0e-5)
    add_bin_dir_argument(parser)
    args = parser.parse_args()
    cpp_trace_compare = args.bin_dir / "plas_trace_compare"

    sys.path.insert(0, str(PLAS_PYTHON_ROOT))
    from plas.core import low_pass_filter  # pylint: disable=import-outside-toplevel

    params = generate_trace_input(args.side, args.channels)
    tensor = torch.from_numpy(params).to(args.device)
    reference = (
        low_pass_filter(tensor, args.filter_x, args.filter_y, "circular", "reflect")
        .detach()
        .cpu()
        .numpy()
        .reshape(-1)
    )

    output = subprocess.check_output(
        [
            str(cpp_trace_compare),
            "--lowpass",
            "--side",
            str(args.side),
            "--channels",
            str(args.channels),
            "--filter-x",
            str(args.filter_x),
            "--filter-y",
            str(args.filter_y),
        ],
        text=True,
    )
    actual = np.fromstring(output, sep="\n", dtype=np.float32)
    if actual.shape != reference.shape:
        raise RuntimeError(f"shape mismatch: cpp={actual.shape} python={reference.shape}")

    diff = np.abs(reference - actual)
    max_abs = float(diff.max(initial=0.0))
    mean_abs = float(diff.mean())
    print(f"count={actual.size}")
    print(f"max_abs={max_abs:.9g}")
    print(f"mean_abs={mean_abs:.9g}")
    if max_abs > args.atol:
        print(f"FAILED: max_abs > atol ({args.atol})", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
