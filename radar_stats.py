import argparse
import glob
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import List, Optional, Sequence

import numpy as np

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    tqdm = None


DEFAULT_CHANNEL_NAMES_7 = ["x", "y", "z", "rcs", "v_r", "v_rc", "time"]
DEFAULT_CHANNEL_NAMES_10 = [
    "x",
    "y",
    "z",
    "rcs",
    "v_r",
    "v_rc",
    "time",
    "p_car",
    "p_ped",
    "p_cyc",
]

# VS Code run configuration:
# - Keep USE_VSCODE_DEFAULTS=True to run this script directly from the editor.
# - Update INPUT_DIR to your radar .bin directory.
VSCODE_RUN_CONFIG = {
    "USE_VSCODE_DEFAULTS": True,
    "INPUT_DIR": f"/scratch/{os.environ.get('USER', 'user')}/vod_radar_preprocessed",
    "GLOB": "*.bin",
    "CHANNELS": 10,
    "MAX_FILES": 0,
    "SAMPLE_PER_FILE": 5000,
    "WORKERS": 0,
    "CHUNKSIZE": 32,
    "SEED": 42,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute per-channel statistics for radar .bin files.")
    parser.add_argument(
        "input_dir",
        type=str,
        nargs="?",
        default=None,
        help="Directory containing radar .bin files.")
    parser.add_argument(
        "--glob",
        type=str,
        default="*.bin",
        help="Glob pattern for files inside input_dir (default: *.bin).")
    parser.add_argument(
        "--channels",
        type=int,
        default=None,
        help="Number of channels per point. If omitted, inferred from first file (supports 7 or 10).")
    parser.add_argument(
        "--max-files",
        type=int,
        default=0,
        help="Limit number of files to process (0 = all).")
    parser.add_argument(
        "--sample-per-file",
        type=int,
        default=5000,
        help="Max random points per file used for quantile estimation (default: 5000).")
    parser.add_argument(
        "--workers",
        type=int,
        default=0,
        help="Number of worker processes (0 = auto, 1 = disable multiprocessing).")
    parser.add_argument(
        "--chunksize",
        type=int,
        default=32,
        help="Task chunk size for multiprocessing map (default: 32).")
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for quantile sampling (default: 42).")
    return parser.parse_args()


def _args_from_vscode_config() -> argparse.Namespace:
    return argparse.Namespace(
        input_dir=VSCODE_RUN_CONFIG["INPUT_DIR"],
        glob=VSCODE_RUN_CONFIG["GLOB"],
        channels=VSCODE_RUN_CONFIG["CHANNELS"],
        max_files=VSCODE_RUN_CONFIG["MAX_FILES"],
        sample_per_file=VSCODE_RUN_CONFIG["SAMPLE_PER_FILE"],
        workers=VSCODE_RUN_CONFIG["WORKERS"],
        chunksize=VSCODE_RUN_CONFIG["CHUNKSIZE"],
        seed=VSCODE_RUN_CONFIG["SEED"],
    )


def infer_channels_from_file(file_path: str) -> int:
    data = np.fromfile(file_path, dtype=np.float32)
    if data.size == 0:
        raise ValueError(f"First file is empty: {file_path}")
    for c in (10, 7):
        if data.size % c == 0:
            return c
    raise ValueError(
        f"Could not infer channel count from file {file_path}. "
        "Pass --channels explicitly.")


def channel_names(num_channels: int) -> List[str]:
    if num_channels == 7:
        return DEFAULT_CHANNEL_NAMES_7
    if num_channels == 10:
        return DEFAULT_CHANNEL_NAMES_10
    return [f"ch_{i}" for i in range(num_channels)]


def read_points(file_path: str, num_channels: int) -> np.ndarray:
    raw = np.fromfile(file_path, dtype=np.float32)
    if raw.size == 0:
        return np.zeros((0, num_channels), dtype=np.float32)
    if raw.size % num_channels != 0:
        raise ValueError(
            f"Invalid shape in {file_path}: {raw.size} values not divisible by {num_channels} channels.")
    return raw.reshape(-1, num_channels)


def _process_file_stats(task: Sequence[object]) -> Optional[dict]:
    file_path, num_channels, sample_per_file, seed = task
    points = read_points(file_path, num_channels)
    if points.shape[0] == 0:
        return None

    pts64 = points.astype(np.float64, copy=False)
    n_points = pts64.shape[0]

    result = {
        "n_points": n_points,
        "ch_min": pts64.min(axis=0),
        "ch_max": pts64.max(axis=0),
        "ch_sum": pts64.sum(axis=0),
        "ch_sum_sq": (pts64 * pts64).sum(axis=0),
        "ch_clip_lo": (pts64 <= -1.0).sum(axis=0),
        "ch_clip_hi": (pts64 >= 1.0).sum(axis=0),
        "sample": None,
    }

    if sample_per_file > 0:
        k = min(sample_per_file, n_points)
        rng = np.random.default_rng(seed)
        idx = rng.choice(n_points, size=k, replace=False)
        result["sample"] = pts64[idx]

    return result


def format_row(name: str, values: Sequence[float]) -> str:
    return (
        f"{name:>8} | "
        f"{values[0]:>12.6f} | {values[1]:>12.6f} | {values[2]:>12.6f} | "
        f"{values[3]:>12.6f} | {values[4]:>12.6f} | {values[5]:>12.6f} | {values[6]:>12.6f} | "
        f"{values[7]:>10.4f} | {values[8]:>10.4f}")


def main() -> None:
    if len(sys.argv) == 1 and VSCODE_RUN_CONFIG.get("USE_VSCODE_DEFAULTS", False):
        args = _args_from_vscode_config()
    else:
        args = parse_args()

    if not args.input_dir:
        raise ValueError(
            "No input directory provided. Set VSCODE_RUN_CONFIG['INPUT_DIR'] "
            "or run with CLI arg: python src/tools/radar_stats.py <input_dir>")

    pattern = os.path.join(args.input_dir, args.glob)
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No files found with pattern: {pattern}")

    if args.max_files > 0:
        files = files[:args.max_files]

    num_channels = args.channels
    if num_channels is None:
        num_channels = infer_channels_from_file(files[0])

    workers = args.workers
    if workers <= 0:
        workers = max(1, (os.cpu_count() or 1) - 1)

    total_points = 0
    files_processed = 0

    ch_min = np.full((num_channels,), np.inf, dtype=np.float64)
    ch_max = np.full((num_channels,), -np.inf, dtype=np.float64)
    ch_sum = np.zeros((num_channels,), dtype=np.float64)
    ch_sum_sq = np.zeros((num_channels,), dtype=np.float64)
    ch_clip_lo = np.zeros((num_channels,), dtype=np.int64)
    ch_clip_hi = np.zeros((num_channels,), dtype=np.int64)
    quantile_samples: List[np.ndarray] = []

    tasks = [
        (file_path, num_channels, args.sample_per_file, args.seed + i)
        for i, file_path in enumerate(files)
    ]

    if workers == 1:
        results_iter = map(_process_file_stats, tasks)
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(_process_file_stats, task) for task in tasks]
            completed_iter = as_completed(futures)
            if tqdm is not None:
                completed_iter = tqdm(completed_iter, total=len(futures), desc="Processing radar files", unit="file")

            for future in completed_iter:
                result = future.result()
                if result is None:
                    continue

                ch_min = np.minimum(ch_min, result["ch_min"])
                ch_max = np.maximum(ch_max, result["ch_max"])
                ch_sum += result["ch_sum"]
                ch_sum_sq += result["ch_sum_sq"]
                ch_clip_lo += result["ch_clip_lo"]
                ch_clip_hi += result["ch_clip_hi"]
                total_points += result["n_points"]
                files_processed += 1

                if result["sample"] is not None:
                    quantile_samples.append(result["sample"])

    if workers == 1:
        if tqdm is not None:
            results_iter = tqdm(results_iter, total=len(files), desc="Processing radar files", unit="file")

        for result in results_iter:
            if result is None:
                continue

            ch_min = np.minimum(ch_min, result["ch_min"])
            ch_max = np.maximum(ch_max, result["ch_max"])
            ch_sum += result["ch_sum"]
            ch_sum_sq += result["ch_sum_sq"]
            ch_clip_lo += result["ch_clip_lo"]
            ch_clip_hi += result["ch_clip_hi"]
            total_points += result["n_points"]
            files_processed += 1

            if result["sample"] is not None:
                quantile_samples.append(result["sample"])

    if total_points == 0:
        raise RuntimeError("All processed files were empty.")

    mean = ch_sum / total_points
    var = np.maximum(ch_sum_sq / total_points - mean * mean, 0.0)
    std = np.sqrt(var)
    pct_clip_lo = 100.0 * ch_clip_lo / total_points
    pct_clip_hi = 100.0 * ch_clip_hi / total_points

    q_data: Optional[np.ndarray]
    if quantile_samples:
        q_data = np.concatenate(quantile_samples, axis=0)
        q01 = np.quantile(q_data, 0.01, axis=0)
        q50 = np.quantile(q_data, 0.50, axis=0)
        q99 = np.quantile(q_data, 0.99, axis=0)
    else:
        q01 = np.full((num_channels,), np.nan)
        q50 = np.full((num_channels,), np.nan)
        q99 = np.full((num_channels,), np.nan)

    names = channel_names(num_channels)

    print("Radar Statistics")
    print(f"Input dir       : {args.input_dir}")
    print(f"Files matched   : {len(files)}")
    print(f"Files processed : {files_processed}")
    print(f"Points total    : {total_points}")
    print(f"Channels        : {num_channels}")
    print(f"Workers         : {workers}")
    print(
        "\n"
        " channel |          min |          max |         mean |          std |          q01 |          q50 |          q99 |  <=-1.0(%) |   >=1.0(%)")
    print("-" * 136)

    for i, name in enumerate(names):
        values = [
            ch_min[i],
            ch_max[i],
            mean[i],
            std[i],
            q01[i],
            q50[i],
            q99[i],
            pct_clip_lo[i],
            pct_clip_hi[i],
        ]
        print(format_row(name, values))


if __name__ == "__main__":
    main()