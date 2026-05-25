#!/usr/bin/env python3
"""Run Python and C++/CUDA VAD-over-break benchmarks on the same input."""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch


REPO_ROOT = Path(__file__).resolve().parents[2]
PLAS_PYTHON_ROOT = REPO_ROOT / "PLAS"
PLAS_EVAL_ROOT = PLAS_PYTHON_ROOT / "eval"

from plas_paths import add_bin_dir_argument  # pylint: disable=wrong-import-position


def run_python(params: torch.Tensor, min_block_size: int, min_blur_radius: int, seed: int, start_step: int, end_step: int) -> list[tuple[float, float, float, float]]:
    from plas import compute_vad, sort_with_plas  # pylint: disable=import-outside-toplevel

    rows: list[tuple[float, float, float, float]] = []
    cuda_params = params.cuda()
    for step in range(start_step, end_step):
        ib_log = -step / 2
        improvement_break = 10**ib_log
        torch.cuda.synchronize()
        start = time.perf_counter()
        sorted_params, _ = sort_with_plas(
            cuda_params.clone(),
            min_block_size=min_block_size,
            min_blur_radius=min_blur_radius,
            improvement_break=improvement_break,
            seed=seed,
            verbose=False,
        )
        torch.cuda.synchronize()
        duration = time.perf_counter() - start
        vad = compute_vad(sorted_params.permute(1, 2, 0).cpu().numpy())
        rows.append((ib_log, improvement_break, duration, float(vad)))
    return rows


def run_cpp(
    raw_path: Path,
    size: int,
    min_block_size: int,
    min_blur_radius: int,
    seed: int,
    start_step: int,
    end_step: int,
    cpp_benchmark: Path,
) -> list[tuple[float, float, float, float, int]]:
    output = subprocess.check_output(
        [
            str(cpp_benchmark),
            "--vad-over-break",
            "--input-f32",
            str(raw_path),
            "--side",
            str(size),
            "--channels",
            "3",
            "--min-block-size",
            str(min_block_size),
            "--min-blur-radius",
            str(min_blur_radius),
            "--seed",
            str(seed),
            "--vad-start-step",
            str(start_step),
            "--vad-end-step",
            str(end_step),
            "--include-reorders",
        ],
        text=True,
    )
    rows: list[tuple[float, float, float, float, int]] = []
    for line in output.splitlines()[1:]:
        if not line.strip():
            continue
        fields = line.split(",")
        rows.append((float(fields[0]), float(fields[1]), float(fields[2]), float(fields[3]), int(fields[4])))
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--min-block-size", type=int, default=16)
    parser.add_argument("--min-blur-radius", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--start-step", type=int, default=4)
    parser.add_argument("--end-step", type=int, default=15)
    add_bin_dir_argument(parser)
    args = parser.parse_args()
    cpp_benchmark = args.bin_dir / "plas_benchmark"

    sys.path.insert(0, str(PLAS_PYTHON_ROOT))
    sys.path.insert(0, str(PLAS_EVAL_ROOT))
    from random_grid import generate_random_colors  # pylint: disable=import-outside-toplevel

    image = generate_random_colors(args.size, args.size)
    params = torch.from_numpy(image).permute(2, 0, 1).float()
    with tempfile.TemporaryDirectory(prefix="plas-vad-") as temp_dir:
        raw_path = Path(temp_dir) / f"input_{args.size}.f32"
        params.numpy().astype(np.float32).tofile(raw_path)
        python_rows = run_python(
            params,
            args.min_block_size,
            args.min_blur_radius,
            args.seed,
            args.start_step,
            args.end_step,
        )
        cpp_rows = run_cpp(
            raw_path,
            args.size,
            args.min_block_size,
            args.min_blur_radius,
            args.seed,
            args.start_step,
            args.end_step,
            cpp_benchmark,
        )

    print("ib_log,imp,python_duration,cpp_duration,python_vad,cpp_vad,cpp_reorders")
    for python_row, cpp_row in zip(python_rows, cpp_rows, strict=True):
        ib_log, imp, python_duration, python_vad = python_row
        _, _, cpp_duration, cpp_vad, cpp_reorders = cpp_row
        print(
            f"{ib_log:.6f},{imp:.6f},{python_duration:.6f},{cpp_duration:.6f},"
            f"{python_vad:.6f},{cpp_vad:.6f},{cpp_reorders}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
