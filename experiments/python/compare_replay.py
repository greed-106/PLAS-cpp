#!/usr/bin/env python3
"""Validate C++/CUDA PLAS against Python PLAS using a replayed random plan."""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch


REPO_ROOT = Path(__file__).resolve().parents[2]
PLAS_PYTHON_ROOT = REPO_ROOT / "PLAS"
PLAS_EVAL_ROOT = PLAS_PYTHON_ROOT / "eval"

from plas_paths import add_bin_dir_argument  # pylint: disable=wrong-import-position

sys.path.insert(0, str(PLAS_PYTHON_ROOT))
sys.path.insert(0, str(PLAS_EVAL_ROOT))

from plas.core import (  # pylint: disable=wrong-import-position
    blocky_to_params,
    l2_dist,
    low_pass_filter,
    params_to_blocky,
    radius_seq,
    solve_assignments_batch_dim,
    squared_l2_distance_with_batch_dim,
)
from random_grid import generate_random_colors  # pylint: disable=wrong-import-position


def reorder_blocky_with_shuffle(
    params_blocky_flat: torch.Tensor,
    grid_indices_blocky_flat: torch.Tensor,
    target_blocky_flat: torch.Tensor,
    shuffled_block_indices: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    shuffled_block_indices_cand = shuffled_block_indices.reshape(-1, 4)
    blockwise_shuffled_params = params_blocky_flat[:, :, shuffled_block_indices_cand]
    blockwise_shuffled_target = target_blocky_flat[:, :, shuffled_block_indices_cand]
    costs = squared_l2_distance_with_batch_dim(blockwise_shuffled_params, blockwise_shuffled_target)
    best_perm_indices = solve_assignments_batch_dim(costs, device=target_blocky_flat.device)
    shuffled_block_indices_cand_exp = shuffled_block_indices_cand.expand_as(best_perm_indices)
    best_positions = torch.gather(shuffled_block_indices_cand_exp, -1, best_perm_indices)
    best_positions_flat = best_positions.flatten(start_dim=1)
    best_positions_exp = best_positions_flat.unsqueeze(1).expand_as(params_blocky_flat)
    best_values = torch.gather(params_blocky_flat, -1, best_positions_exp)
    best_grid_indices = torch.gather(grid_indices_blocky_flat, -1, best_positions_flat.unsqueeze(1))
    shuffled_block_indices_cand_flat = shuffled_block_indices_cand.flatten(start_dim=0)
    params_blocky_flat[:, :, shuffled_block_indices_cand_flat] = best_values
    grid_indices_blocky_flat[:, :, shuffled_block_indices_cand_flat] = best_grid_indices
    return params_blocky_flat, grid_indices_blocky_flat.contiguous()


def traced_sort(
    params: torch.Tensor,
    min_block_size: int,
    min_blur_radius: int,
    improvement_break: float,
    seed: int,
    max_radius_count: int,
    max_reorders_per_block_config: int,
) -> tuple[torch.Tensor, torch.Tensor, list[dict]]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    channels, height, width = params.shape
    assert height == width
    radii = list(radius_seq(max_radius=height / 2 - 1, min_radius=min_blur_radius, radius_update=0.95))
    if max_radius_count > 0:
        radii = radii[:max_radius_count]

    grid_indices = torch.arange(0, height * width, dtype=torch.int32, device=params.device).reshape((height, width)).unsqueeze(0)
    plan: list[dict] = []
    block_divisor = 1

    with torch.inference_mode():
        for radius in radii:
            filter_size_x = min(width - 1, int(2 * radius + 1))
            filter_size_y = min(height - 1, int(2 * radius + 1))
            target = low_pass_filter(params, filter_size_x, filter_size_y, "circular", "reflect")

            block_size = filter_size_x + 1
            block_size = min(block_size, height)
            block_size = block_size // 2 * 2
            block_size = max(block_size, min_block_size)
            num_pixel_blocks = height // block_size

            block_config = 0
            while True:
                shift_y = int(np.random.randint(0, block_size))
                shift_x = int(np.random.randint(0, block_size))
                params_rolled, params_blocky_flat = params_to_blocky(
                    params, block_size, block_divisor, num_pixel_blocks, shift_y, shift_x
                )
                target_rolled, target_blocky_flat = params_to_blocky(
                    target, block_size, block_divisor, num_pixel_blocks, shift_y, shift_x
                )
                grid_indices_rolled, grid_indices_blocky_flat = params_to_blocky(
                    grid_indices, block_size, block_divisor, num_pixel_blocks, shift_y, shift_x
                )

                previous_distance = l2_dist(params_blocky_flat, target_blocky_flat)
                entry = {
                    "radius": int(radius),
                    "filter_size_x": int(filter_size_x),
                    "filter_size_y": int(filter_size_y),
                    "block_size": int(block_size),
                    "block_config": int(block_config),
                    "shift_y": shift_y,
                    "shift_x": shift_x,
                    "shuffles": [],
                    "stats": [],
                }
                inner_iteration = 0
                has_improved = False
                while True:
                    shuffled = torch.randperm(block_size * block_size, device=params.device)
                    entry["shuffles"].append(shuffled.detach().cpu().numpy().astype(np.int32))
                    params_blocky_flat, grid_indices_blocky_flat = reorder_blocky_with_shuffle(
                        params_blocky_flat,
                        grid_indices_blocky_flat,
                        target_blocky_flat,
                        shuffled,
                    )
                    current_distance = l2_dist(params_blocky_flat, target_blocky_flat)
                    improvement_factor = 0.0 if previous_distance == 0 else 1 - (current_distance / previous_distance)
                    entry["stats"].append(
                        {
                            "radius": int(radius),
                            "filter_size_x": int(filter_size_x),
                            "filter_size_y": int(filter_size_y),
                            "block_size": int(block_size),
                            "block_config": int(block_config),
                            "inner_iteration": int(inner_iteration),
                            "shift_y": int(shift_y),
                            "shift_x": int(shift_x),
                            "previous_distance": float(previous_distance),
                            "current_distance": float(current_distance),
                            "improvement_factor": float(improvement_factor),
                        }
                    )
                    if improvement_factor < improvement_break:
                        break
                    previous_distance = current_distance
                    inner_iteration += 1
                    has_improved = True
                    if max_reorders_per_block_config > 0 and inner_iteration >= max_reorders_per_block_config:
                        break

                plan.append(entry)
                params = blocky_to_params(
                    params_rolled,
                    params_blocky_flat,
                    block_size,
                    block_divisor,
                    num_pixel_blocks,
                    shift_y,
                    shift_x,
                ).contiguous()
                grid_indices = blocky_to_params(
                    grid_indices_rolled,
                    grid_indices_blocky_flat,
                    block_size,
                    block_divisor,
                    num_pixel_blocks,
                    shift_y,
                    shift_x,
                ).contiguous()
                if not has_improved and block_config >= 3:
                    break
                block_config += 1

    return params, grid_indices, plan


def write_plan(path: Path, channels: int, side: int, plan: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as file:
        file.write("PLAS_REPLAY_V1\n")
        file.write(f"shape {channels} {side}\n")
        for entry in plan:
            file.write(
                "block "
                f"{entry['radius']} {entry['filter_size_x']} {entry['filter_size_y']} "
                f"{entry['block_size']} {entry['block_config']} {entry['shift_y']} {entry['shift_x']} "
                f"{len(entry['shuffles'])}\n"
            )
            for shuffle in entry["shuffles"]:
                values = " ".join(str(int(value)) for value in shuffle)
                file.write(f"shuffle {len(shuffle)} {values}\n")


def flatten_stats(plan: list[dict]) -> list[dict]:
    stats: list[dict] = []
    for entry in plan:
        stats.extend(entry["stats"])
    return stats


def read_cpp_stats(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    int_fields = {
        "radius",
        "filter_size_x",
        "filter_size_y",
        "block_size",
        "block_config",
        "inner_iteration",
        "shift_y",
        "shift_x",
    }
    float_fields = {"previous_distance", "current_distance", "improvement_factor"}
    parsed: list[dict] = []
    for row in rows:
        parsed_row: dict = {}
        for field in int_fields:
            parsed_row[field] = int(row[field])
        for field in float_fields:
            parsed_row[field] = float(row[field])
        parsed.append(parsed_row)
    return parsed


def compare_stats(python_stats: list[dict], cpp_stats: list[dict], stats_atol: float, stats_rtol: float) -> tuple[bool, float, float]:
    if len(python_stats) != len(cpp_stats):
        return False, float("inf"), float("inf")

    int_fields = [
        "radius",
        "filter_size_x",
        "filter_size_y",
        "block_size",
        "block_config",
        "inner_iteration",
        "shift_y",
        "shift_x",
    ]
    float_fields = ["previous_distance", "current_distance", "improvement_factor"]
    max_abs = 0.0
    max_rel = 0.0
    for py_row, cpp_row in zip(python_stats, cpp_stats, strict=True):
        for field in int_fields:
            if py_row[field] != cpp_row[field]:
                return False, float("inf"), float("inf")
        for field in float_fields:
            diff = abs(float(py_row[field]) - float(cpp_row[field]))
            denom = max(abs(float(py_row[field])), abs(float(cpp_row[field])), 1.0)
            rel = diff / denom
            max_abs = max(max_abs, diff)
            max_rel = max(max_rel, rel)
            if diff > stats_atol and rel > stats_rtol:
                return False, max_abs, max_rel
    return True, max_abs, max_rel


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--side", type=int, default=16)
    parser.add_argument("--channels", type=int, default=3)
    parser.add_argument("--input-f32", type=Path)
    parser.add_argument("--plan-out", type=Path)
    parser.add_argument("--python-output-f32", type=Path)
    parser.add_argument("--python-indices-i32", type=Path)
    parser.add_argument("--min-block-size", type=int, default=4)
    parser.add_argument("--min-blur-radius", type=int, default=6)
    parser.add_argument("--improvement-break", type=float, default=1.0e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-radius-count", type=int, default=1)
    parser.add_argument("--max-reorders-per-block-config", type=int, default=4)
    parser.add_argument("--atol", type=float, default=1.0e-4)
    parser.add_argument("--stats-atol", type=float, default=1.0e-2)
    parser.add_argument("--stats-rtol", type=float, default=1.0e-6)
    add_bin_dir_argument(parser)
    args = parser.parse_args()
    cpp_replay_runner = args.bin_dir / "plas_replay_runner"

    if args.input_f32 is None:
        if args.channels != 3:
            raise RuntimeError("generated random colors require --channels 3")
        image = generate_random_colors(args.side, args.side)
        params_cpu = torch.from_numpy(image).permute(2, 0, 1).float()
    else:
        values = np.fromfile(args.input_f32, dtype=np.float32)
        expected = args.channels * args.side * args.side
        if values.size != expected:
            raise RuntimeError(f"input size mismatch: got {values.size}, expected {expected}")
        params_cpu = torch.from_numpy(values.reshape(args.channels, args.side, args.side)).float()
    params = params_cpu.cuda()
    sorted_params, sorted_indices, plan = traced_sort(
        params,
        args.min_block_size,
        args.min_blur_radius,
        args.improvement_break,
        args.seed,
        args.max_radius_count,
        args.max_reorders_per_block_config,
    )

    with tempfile.TemporaryDirectory(prefix="plas-replay-") as temp_dir:
        temp_path = Path(temp_dir)
        raw_input = temp_path / "input.f32"
        replay_plan = temp_path / "plan.txt"
        cpp_output = temp_path / "cpp_output.f32"
        cpp_indices = temp_path / "cpp_indices.i32"
        cpp_stats_path = temp_path / "cpp_stats.csv"
        params_cpu.numpy().astype(np.float32).tofile(raw_input)
        write_plan(replay_plan, args.channels, args.side, plan)
        if args.plan_out is not None:
            write_plan(args.plan_out, args.channels, args.side, plan)
        if args.python_output_f32 is not None:
            if args.python_output_f32.parent:
                args.python_output_f32.parent.mkdir(parents=True, exist_ok=True)
            sorted_params.detach().cpu().numpy().astype(np.float32).tofile(args.python_output_f32)
        if args.python_indices_i32 is not None:
            if args.python_indices_i32.parent:
                args.python_indices_i32.parent.mkdir(parents=True, exist_ok=True)
            sorted_indices.detach().cpu().numpy().astype(np.int32).tofile(args.python_indices_i32)

        subprocess.check_call(
            [
                str(cpp_replay_runner),
                "--input-f32",
                str(raw_input),
                "--side",
                str(args.side),
                "--channels",
                str(args.channels),
                "--min-block-size",
                str(args.min_block_size),
                "--min-blur-radius",
                str(args.min_blur_radius),
                "--improvement-break",
                str(args.improvement_break),
                "--replay-plan",
                str(replay_plan),
                "--output-f32",
                str(cpp_output),
                "--output-indices-i32",
                str(cpp_indices),
                "--output-stats-csv",
                str(cpp_stats_path),
            ],
            stdout=subprocess.DEVNULL,
        )

        cpp_params = np.fromfile(cpp_output, dtype=np.float32)
        cpp_grid_indices = np.fromfile(cpp_indices, dtype=np.int32)
        python_params = sorted_params.detach().cpu().numpy().reshape(-1)
        python_grid_indices = sorted_indices.detach().cpu().numpy().reshape(-1)
        param_diff = np.abs(python_params - cpp_params)
        index_equal = bool(np.array_equal(python_grid_indices, cpp_grid_indices))
        python_stats = flatten_stats(plan)
        cpp_stats = read_cpp_stats(cpp_stats_path)
        stats_equal, stats_max_abs, stats_max_rel = compare_stats(
            python_stats,
            cpp_stats,
            args.stats_atol,
            args.stats_rtol,
        )

    max_abs = float(param_diff.max(initial=0.0))
    mean_abs = float(param_diff.mean())
    print(f"plan_block_configs={len(plan)}")
    print(f"plan_reorders={sum(len(entry['shuffles']) for entry in plan)}")
    print(f"param_max_abs={max_abs:.9g}")
    print(f"param_mean_abs={mean_abs:.9g}")
    print(f"indices_equal={index_equal}")
    print(f"stats_equal={stats_equal}")
    print(f"stats_max_abs={stats_max_abs:.9g}")
    print(f"stats_max_rel={stats_max_rel:.9g}")
    if max_abs > args.atol or not index_equal or not stats_equal:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
