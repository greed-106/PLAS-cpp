#!/usr/bin/env python3
"""Benchmark Python PLAS and C++/CUDA PLAS on a 3DGS PLY subset."""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from plyfile import PlyData


REPO_ROOT = Path(__file__).resolve().parents[2]
PLAS_PYTHON_ROOT = REPO_ROOT / "PLAS"
C0 = 0.28209479177387814

from plas_paths import add_bin_dir_argument  # pylint: disable=wrong-import-position


def prune_gaussians(df: pd.DataFrame, num_to_keep: int) -> pd.DataFrame:
    scaling = np.exp((df["scale_0"] + df["scale_1"] + df["scale_2"]).astype(np.float64))
    opacity = 1.0 / (1.0 + np.exp(-df["opacity"].astype(np.float64)))
    work = df.copy()
    work["impact"] = scaling * opacity
    return work.sort_values("impact", ascending=False).head(num_to_keep)


def sh2rgb(values: np.ndarray) -> np.ndarray:
    return values * C0 + 0.5


def load_ply_subset(path: Path, max_vertices: int | None) -> pd.DataFrame:
    ply = PlyData.read(path)
    data = ply["vertex"].data
    if max_vertices is not None:
        data = data[:max_vertices]
    return pd.DataFrame(data)


def make_params(df: pd.DataFrame, min_block_size: int, seed: int) -> tuple[torch.Tensor, int]:
    num_gaussians = len(df)
    side = int(np.sqrt(num_gaussians))
    side = side // min_block_size * min_block_size
    if side <= 0:
        raise RuntimeError("Not enough vertices for requested min block size")
    df = prune_gaussians(df, side * side)
    df = df.sample(frac=1, random_state=seed)

    coords = df[["x", "y", "z"]].values.astype(np.float32)
    coord_min = coords.min()
    coord_range = coords.max() - coord_min
    coords = (coords - coord_min) / coord_range * 255.0

    dc_values = df.loc[:, df.columns.str.startswith("f_dc")].values.astype(np.float32)
    rgb = np.clip(sh2rgb(dc_values), 0.0, 1.0) * 255.0
    params = np.concatenate([coords, rgb], axis=1).astype(np.float32)
    tensor = torch.from_numpy(params).float().cuda().permute(1, 0).reshape(-1, side, side).contiguous()
    return tensor, side


def run_python_sort(params: torch.Tensor, min_block_size: int, min_blur_radius: int, improvement_break: float, seed: int) -> tuple[float, float]:
    sys.path.insert(0, str(PLAS_PYTHON_ROOT))
    from plas import compute_vad, sort_with_plas  # pylint: disable=import-outside-toplevel

    torch.cuda.synchronize()
    start = time.perf_counter()
    sorted_params, _ = sort_with_plas(
        params.clone(),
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


def run_cpp_sort(
    input_path: Path,
    output_path: Path,
    max_vertices: int,
    min_block_size: int,
    min_blur_radius: int,
    improvement_break: float,
    seed: int,
    cpp_sort_ply: Path,
) -> tuple[float, int, int, int]:
    output = subprocess.check_output(
        [
            str(cpp_sort_ply),
            "--input",
            str(input_path),
            "--output",
            str(output_path),
            "--max-vertices",
            str(max_vertices),
            "--min-block-size",
            str(min_block_size),
            "--min-blur-radius",
            str(min_blur_radius),
            "--improvement-break",
            str(improvement_break),
            "--seed",
            str(seed),
        ],
        text=True,
    )
    match = re.search(r"Sorted side=(\d+) vertices=(\d+) duration_ms=([0-9.]+) reorders=(\d+)", output)
    if match is None:
        raise RuntimeError(f"Unable to parse plas_sort_ply output:\n{output}")
    side = int(match.group(1))
    vertices = int(match.group(2))
    duration = float(match.group(3)) / 1000.0
    reorders = int(match.group(4))
    return duration, side, vertices, reorders


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=REPO_ROOT / "data" / "test-binary.ply")
    parser.add_argument("--max-vertices", type=int, default=65536)
    parser.add_argument("--min-block-size", type=int, default=16)
    parser.add_argument("--min-blur-radius", type=int, default=1)
    parser.add_argument("--improvement-break", type=float, default=1.0e-4)
    parser.add_argument("--seed", type=int, default=42)
    add_bin_dir_argument(parser)
    args = parser.parse_args()
    cpp_sort_ply = args.bin_dir / "plas_sort_ply"

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    df = load_ply_subset(args.input, args.max_vertices)
    params, side = make_params(df, args.min_block_size, args.seed)
    python_duration, python_vad = run_python_sort(
        params,
        args.min_block_size,
        args.min_blur_radius,
        args.improvement_break,
        args.seed,
    )

    with tempfile.TemporaryDirectory(prefix="plas-ply-") as temp_dir:
        cpp_output = Path(temp_dir) / "sorted.ply"
        cpp_duration, cpp_side, cpp_vertices, cpp_reorders = run_cpp_sort(
            args.input,
            cpp_output,
            args.max_vertices,
            args.min_block_size,
            args.min_blur_radius,
            args.improvement_break,
            args.seed,
            cpp_sort_ply,
        )

    print("max_vertices,side,vertices,python_duration,cpp_duration,python_vad,cpp_reorders")
    print(
        f"{args.max_vertices},{side},{side * side},"
        f"{python_duration:.6f},{cpp_duration:.6f},{python_vad:.6f},{cpp_reorders}"
    )
    if cpp_side != side or cpp_vertices != side * side:
        print(
            f"WARNING: C++ shape differs: cpp_side={cpp_side} cpp_vertices={cpp_vertices}",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
