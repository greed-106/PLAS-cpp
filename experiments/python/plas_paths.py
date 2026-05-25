from __future__ import annotations

import os
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]


def cpp_bin_dir(default_build_dir: str = "build/linux/x86_64/release") -> Path:
    value = os.environ.get("PLAS_CPP_BIN_DIR")
    if value:
        return Path(value)
    return REPO_ROOT / default_build_dir


def add_bin_dir_argument(parser) -> None:
    parser.add_argument(
        "--bin-dir",
        type=Path,
        default=cpp_bin_dir(),
        help="Directory containing PLAS-cpp command line tools. "
        "Defaults to $PLAS_CPP_BIN_DIR or build/linux/x86_64/release.",
    )
