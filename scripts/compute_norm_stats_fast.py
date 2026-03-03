"""Fast norm stats computation for camera pose dataset.

Bypasses the full data pipeline (no image loading, no JAX) by reading
parquet files directly with pandas. Only looks at frame_index=0 per episode
(which is safe because:
  - `action` (camera pose) is identical across all 16 frames in an episode
  - `state` (joint positions) at frame 0 gives a representative distribution)

Runs in ~30 seconds vs ~10 hours for the full pipeline.
"""

import pathlib
import sys

import numpy as np
import tqdm

# Add openpi src to path so we can import normalize
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "src"))

import openpi.shared.normalize as normalize
import openpi.training.config as _config

try:
    import pandas as pd
except ImportError:
    raise SystemExit("pandas not found — run: uv pip install pandas pyarrow")


def main(config_name: str = "pi0_camera_pose_low_mem"):
    config = _config.get_config(config_name)
    data_config = config.data.create(config.assets_dirs, config.model)
    repo_id = data_config.repo_id

    if repo_id is None:
        raise ValueError("No repo_id in data config")

    dataset_root = pathlib.Path(repo_id)
    if not dataset_root.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_root.resolve()}")

    parquet_files = sorted(dataset_root.glob("data/**/*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No parquet files found under {dataset_root}/data/")

    print(f"Found {len(parquet_files)} parquet files in {dataset_root}")
    print("Reading frame_index=0 from each episode (skips 15/16 duplicate frames)...")

    state_stats = normalize.RunningStats()
    actions_stats = normalize.RunningStats()

    batch_state = []
    batch_actions = []
    BATCH = 256  # accumulate before updating running stats

    for pf in tqdm.tqdm(parquet_files, desc="Parquets"):
        df = pd.read_parquet(pf, columns=["frame_index", "observation.state", "action"])
        # Only the first frame of each episode — avoids 16x duplication
        row = df[df["frame_index"] == 0]
        if row.empty:
            continue

        for _, r in row.iterrows():
            batch_state.append(r["observation.state"])
            batch_actions.append(r["action"])

        if len(batch_state) >= BATCH:
            state_stats.update(np.stack(batch_state))
            actions_stats.update(np.stack(batch_actions))
            batch_state, batch_actions = [], []

    # Flush remainder
    if batch_state:
        state_stats.update(np.stack(batch_state))
        actions_stats.update(np.stack(batch_actions))

    norm_stats = {
        "state": state_stats.get_statistics(),
        "actions": actions_stats.get_statistics(),
    }

    output_path = config.assets_dirs / repo_id
    print(f"\nWriting norm stats to: {output_path}")
    normalize.save(output_path, norm_stats)

    # Print a summary
    s = norm_stats["state"]
    a = norm_stats["actions"]
    print(f"\nstate  mean: {s.mean.round(4)}")
    print(f"state  std:  {s.std.round(4)}")
    print(f"actions mean (first 9): {a.mean[:9].round(4)}")
    print(f"actions std  (first 9): {a.std[:9].round(4)}")
    print(f"actions std  (pad 9:24): {a.std[9:].round(4)}  <- should be ~0")
    print("\nDone.")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--config-name", default="pi0_camera_pose_low_mem")
    args = p.parse_args()
    main(args.config_name)
