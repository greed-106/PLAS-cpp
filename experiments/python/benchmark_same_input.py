#!/usr/bin/env python3
"""Run Python PLAS and C++/CUDA PLAS on the same generated raw inputs."""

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


def run_python(
    params: torch.Tensor,
    min_block_size: int,
    min_blur_radius: int,
    improvement_break: float,
    seed: int,
) -> tuple[float, float]:
    from plas import compute_vad, sort_with_plas  # pylint: disable=import-outside-toplevel

    cuda_params = params.cuda()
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
    return duration, float(vad)


def run_cpp(
    raw_path: Path,
    side: int,
    min_block_size: int,
    min_blur_radius: int,
    improvement_break: float,
    seed: int,
    cpp_benchmark: Path,
) -> tuple[float, float, int]:
    output = subprocess.check_output(
        [
            str(cpp_benchmark),
            "--input-f32",
            str(raw_path),
            "--side",
            str(side),
            "--channels",
            "3",
            "--min-block-size",
            str(min_block_size),
            "--min-blur-radius",
            str(min_blur_radius),
            "--improvement-break",
            str(improvement_break),
            "--seed",
            str(seed),
            "--include-reorders",
        ],
        text=True,
    )
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    fields = lines[-1].split(",")
    return float(fields[2]), float(fields[3]), int(fields[4])


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start-pow2", type=int, default=4)
    parser.add_argument("--end-pow2", type=int, default=6)
    parser.add_argument("--step", type=int, default=1)
    parser.add_argument("--min-block-size", type=int, default=4)
    parser.add_argument("--min-blur-radius", type=int, default=6)
    parser.add_argument("--improvement-break", type=float, default=1.0e-4)
    parser.add_argument("--seed", type=int, default=42)
    add_bin_dir_argument(parser)
    args = parser.parse_args()
    cpp_benchmark = args.bin_dir / "plas_benchmark"

    sys.path.insert(0, str(PLAS_PYTHON_ROOT))
    sys.path.insert(0, str(PLAS_EVAL_ROOT))
    from random_grid import generate_random_colors  # pylint: disable=import-outside-toplevel

    print("i,size,python_duration,cpp_duration,python_vad,cpp_vad,cpp_reorders")
    with tempfile.TemporaryDirectory(prefix="plas-bench-") as temp_dir:
        temp_path = Path(temp_dir)
        for exponent in range(args.start_pow2, args.end_pow2, args.step):
            side = 2**exponent
            image = generate_random_colors(side, side)
            params = torch.from_numpy(image).permute(2, 0, 1).float()
            raw_path = temp_path / f"input_{side}.f32"
            params.numpy().astype(np.float32).tofile(raw_path)

            python_duration, python_vad = run_python(
                params,
                args.min_block_size,
                args.min_blur_radius,
                args.improvement_break,
                args.seed,
            )
            cpp_duration, cpp_vad, cpp_reorders = run_cpp(
                raw_path,
                side,
                args.min_block_size,
                args.min_blur_radius,
                args.improvement_break,
                args.seed,
                cpp_benchmark,
            )
            print(
                f"{exponent},{side},{python_duration:.6f},{cpp_duration:.6f},"
                f"{python_vad:.6f},{cpp_vad:.6f},{cpp_reorders}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
