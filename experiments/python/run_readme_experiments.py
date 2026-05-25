#!/usr/bin/env python3
"""Reproduce PLAS README-style experiments for Python and C++/CUDA."""

from __future__ import annotations

import argparse
import csv
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
MPL_CACHE_DIR = REPO_ROOT / "build" / "matplotlib-cache"
MPL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CACHE_DIR))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image


PLAS_ROOT = REPO_ROOT / "PLAS"
PLAS_EVAL_ROOT = PLAS_ROOT / "eval"

sys.path.insert(0, str(PLAS_ROOT))
sys.path.insert(0, str(PLAS_EVAL_ROOT))

from plas import compute_vad, sort_with_plas  # pylint: disable=wrong-import-position
from plas_paths import cpp_bin_dir  # pylint: disable=wrong-import-position
from random_grid import generate_random_colors  # pylint: disable=wrong-import-position


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bin-dir", type=Path, default=cpp_bin_dir())
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "experiments" / "out")
    parser.add_argument("--start-pow2", type=int, default=6)
    parser.add_argument("--end-pow2", type=int, default=12)
    parser.add_argument("--runtime-step", type=int, default=1)
    parser.add_argument("--vad-start-step", type=int, default=4)
    parser.add_argument("--vad-end-step", type=int, default=15)
    parser.add_argument("--image", type=Path, default=PLAS_ROOT / "img" / "VanGogh-starry_night.jpg")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-runtime", action="store_true")
    parser.add_argument("--skip-vad", action="store_true")
    parser.add_argument("--skip-image", action="store_true")
    return parser.parse_args()


def write_rows(path: Path, header: list[str], rows: list[list[float | int | str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)


def save_chw_png(path: Path, tensor_chw: torch.Tensor) -> None:
    array = tensor_chw.detach().cpu().permute(1, 2, 0).numpy()
    array = np.clip(array, 0, 255).astype(np.uint8)
    Image.fromarray(array, mode="RGB").save(path)


def run_cpp_raw(
    bin_dir: Path,
    raw_path: Path,
    side: int,
    channels: int,
    min_block_size: int,
    min_blur_radius: int,
    improvement_break: float,
    seed: int,
    output_f32: Path | None = None,
    border_x: str = "circular",
    border_y: str = "reflect",
) -> tuple[float, float, int]:
    command = [
        str(bin_dir / "plas_benchmark"),
        "--input-f32",
        str(raw_path),
        "--side",
        str(side),
        "--channels",
        str(channels),
        "--min-block-size",
        str(min_block_size),
        "--min-blur-radius",
        str(min_blur_radius),
        "--improvement-break",
        str(improvement_break),
        "--seed",
        str(seed),
        "--border-x",
        border_x,
        "--border-y",
        border_y,
        "--include-reorders",
    ]
    if output_f32 is not None:
        command.extend(["--output-f32", str(output_f32)])
    output = subprocess.check_output(command, text=True)
    fields = [line for line in output.splitlines() if line.strip()][-1].split(",")
    return float(fields[2]), float(fields[3]), int(fields[4])


def run_runtime_over_size(args: argparse.Namespace) -> list[list[float | int]]:
    rows: list[list[float | int]] = []
    with tempfile.TemporaryDirectory(prefix="plas-exp-runtime-") as temp_dir:
        temp_path = Path(temp_dir)
        for exponent in range(args.start_pow2, args.end_pow2, args.runtime_step):
            side = 2**exponent
            image = generate_random_colors(side, side)
            params = torch.from_numpy(image).permute(2, 0, 1).float()
            raw_path = temp_path / f"runtime_{side}.f32"
            params.numpy().astype(np.float32).tofile(raw_path)

            cuda_params = params.cuda()
            torch.cuda.synchronize()
            start = time.perf_counter()
            py_sorted, _ = sort_with_plas(cuda_params.clone(), improvement_break=1.0e-4, seed=args.seed, verbose=False)
            torch.cuda.synchronize()
            python_duration = time.perf_counter() - start
            python_vad = float(compute_vad(py_sorted.permute(1, 2, 0).cpu().numpy()))

            cpp_duration, cpp_vad, cpp_reorders = run_cpp_raw(
                args.bin_dir,
                raw_path,
                side,
                3,
                16,
                1,
                1.0e-4,
                args.seed,
            )
            rows.append([exponent, side, python_duration, cpp_duration, python_vad, cpp_vad, cpp_reorders])
            print(f"runtime size={side}: python={python_duration:.6f}s cpp={cpp_duration:.6f}s", flush=True)
    return rows


def run_vad_over_break(args: argparse.Namespace) -> list[list[float | int]]:
    side = 512
    rows: list[list[float | int]] = []
    image = generate_random_colors(side, side)
    params = torch.from_numpy(image).permute(2, 0, 1).float()
    with tempfile.TemporaryDirectory(prefix="plas-exp-vad-") as temp_dir:
        temp_path = Path(temp_dir)
        raw_path = temp_path / "vad_512.f32"
        params.numpy().astype(np.float32).tofile(raw_path)
        cuda_params = params.cuda()
        _ = sort_with_plas(cuda_params.clone(), improvement_break=1.0e-2, seed=args.seed, verbose=False)
        for step in range(args.vad_start_step, args.vad_end_step):
            ib_log = -step / 2
            improvement_break = 10**ib_log
            torch.cuda.synchronize()
            start = time.perf_counter()
            py_sorted, _ = sort_with_plas(
                cuda_params.clone(),
                improvement_break=improvement_break,
                seed=args.seed,
                verbose=False,
            )
            torch.cuda.synchronize()
            python_duration = time.perf_counter() - start
            python_vad = float(compute_vad(py_sorted.permute(1, 2, 0).cpu().numpy()))
            cpp_duration, cpp_vad, cpp_reorders = run_cpp_raw(
                args.bin_dir,
                raw_path,
                side,
                3,
                16,
                1,
                improvement_break,
                args.seed,
            )
            rows.append([ib_log, improvement_break, python_duration, cpp_duration, python_vad, cpp_vad, cpp_reorders])
            print(f"vad ib_log={ib_log}: python={python_duration:.6f}s cpp={cpp_duration:.6f}s", flush=True)
    return rows


def run_starry_night(args: argparse.Namespace) -> list[list[str | float | int]]:
    image = Image.open(args.image).convert("RGB")
    array = np.asarray(image, dtype=np.float32)
    flat_hwc = array.reshape(-1, 3)
    side = int(math.sqrt(flat_hwc.shape[0]))
    truncated = flat_hwc[: side * side].reshape(side, side, 3)
    params = torch.from_numpy(truncated).permute(2, 0, 1).float()
    rows: list[list[str | float | int]] = []
    args.output_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(truncated.astype(np.uint8), mode="RGB").save(args.output_dir / "starry_night_truncated.png")

    with tempfile.TemporaryDirectory(prefix="plas-exp-image-") as temp_dir:
        temp_path = Path(temp_dir)
        raw_path = temp_path / "starry.f32"
        cpp_output = temp_path / "starry_cpp.f32"
        params.numpy().astype(np.float32).tofile(raw_path)

        cuda_params = params.cuda()
        torch.cuda.synchronize()
        start = time.perf_counter()
        py_sorted, _ = sort_with_plas(
            cuda_params.clone(),
            improvement_break=1.0e-4,
            border_type_x="reflect",
            border_type_y="reflect",
            seed=args.seed,
            verbose=False,
        )
        torch.cuda.synchronize()
        python_duration = time.perf_counter() - start
        save_chw_png(args.output_dir / "starry_night_python_plas.png", py_sorted)
        python_vad = float(compute_vad(py_sorted.permute(1, 2, 0).cpu().numpy()))

        cpp_duration, cpp_vad, cpp_reorders = run_cpp_raw(
            args.bin_dir,
            raw_path,
            side,
            3,
            16,
            1,
            1.0e-4,
            args.seed,
            cpp_output,
            border_x="reflect",
            border_y="reflect",
        )
        cpp_values = np.fromfile(cpp_output, dtype=np.float32).reshape(3, side, side)
        save_chw_png(args.output_dir / "starry_night_cpp_plas.png", torch.from_numpy(cpp_values))
        rows.append(["starry_night", side, python_duration, cpp_duration, python_vad, cpp_vad, cpp_reorders])
    return rows


def plot_runtime(
    output_dir: Path,
    rows: list[list[float | int | str]],
    filename: str = "runtime_over_size.png",
    title: str = "PLAS runtime over grid size",
) -> None:
    sizes = [row[1] for row in rows]
    python_duration = [row[2] for row in rows]
    cpp_duration = [row[3] for row in rows]
    plt.figure(figsize=(7, 4))
    plt.plot(sizes, python_duration, marker="o", label="Python PLAS")
    plt.plot(sizes, cpp_duration, marker="o", label="C++/CUDA PLAS")
    plt.xscale("log", base=2)
    plt.yscale("log")
    plt.xlabel("Grid side length")
    plt.ylabel("Duration (s)")
    plt.title(title)
    plt.grid(True, which="both", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / filename, dpi=180)
    plt.close()


def plot_vad(output_dir: Path, rows: list[list[float | int]]) -> None:
    ib_logs = [row[0] for row in rows]
    python_vad = [row[4] for row in rows]
    cpp_vad = [row[5] for row in rows]
    python_duration = [row[2] for row in rows]
    cpp_duration = [row[3] for row in rows]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(ib_logs, python_vad, marker="o", label="Python PLAS")
    axes[0].plot(ib_logs, cpp_vad, marker="o", label="C++/CUDA PLAS")
    axes[0].set_xlabel("log10(improvement_break)")
    axes[0].set_ylabel("VAD")
    axes[0].set_title("VAD over break threshold")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(ib_logs, python_duration, marker="o", label="Python PLAS")
    axes[1].plot(ib_logs, cpp_duration, marker="o", label="C++/CUDA PLAS")
    axes[1].set_xlabel("log10(improvement_break)")
    axes[1].set_ylabel("Duration (s)")
    axes[1].set_title("Runtime over break threshold")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(output_dir / "vad_over_break.png", dpi=180)
    plt.close(fig)


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if not args.skip_runtime:
        runtime_rows = run_runtime_over_size(args)
        write_rows(
            args.output_dir / "runtime_over_size.csv",
            ["i", "size", "python_duration", "cpp_duration", "python_vad", "cpp_vad", "cpp_reorders"],
            runtime_rows,
        )
        plot_runtime(args.output_dir, runtime_rows)

    if not args.skip_vad:
        vad_rows = run_vad_over_break(args)
        write_rows(
            args.output_dir / "vad_over_break.csv",
            ["ib_log", "imp", "python_duration", "cpp_duration", "python_vad", "cpp_vad", "cpp_reorders"],
            vad_rows,
        )
        plot_vad(args.output_dir, vad_rows)

    if not args.skip_image:
        image_rows = run_starry_night(args)
        write_rows(
            args.output_dir / "starry_night.csv",
            ["name", "side", "python_duration", "cpp_duration", "python_vad", "cpp_vad", "cpp_reorders"],
            image_rows,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
