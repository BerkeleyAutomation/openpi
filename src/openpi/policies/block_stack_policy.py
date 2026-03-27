"""Block Stack Policy — pi0 input/output transforms for block stacking.

Copy into: dependencies/openpi/src/openpi/policies/block_stack_policy.py

This file defines how data flows INTO and OUT OF the pi0 model for the
block stacking task. Parallels camera_pose_policy.py but for visuomotor
control instead of camera extrinsic prediction.

Data flow:
    LeRobot parquet → RepackTransform → BlockStackInputs → ModelTransform → pi0
    pi0 output → BlockStackOutputs → 7-D action (6D EEF delta + gripper)
"""

import dataclasses
import pathlib

import einops
import numpy as np
from PIL import Image as PILImage

from openpi import transforms
from openpi.models import model as _model


def make_block_stack_example() -> dict:
    """Creates a random input example for smoke-testing the transform pipeline.

    Usage:
        example = make_block_stack_example()
        transform = BlockStackInputs()
        output = transform(example)
        print(output.keys())
    """
    return {
        "observation/state": np.random.rand(7).astype(np.float32),
        "observation/image": np.random.randint(
            256, size=(480, 480, 3), dtype=np.uint8
        ),
        "prompt": "stack the red block on the green block",
    }


def _parse_image(image, dataset_root: str | pathlib.Path | None = None) -> np.ndarray:
    """Ensure image is uint8 HWC format.

    Handles:
      0. String path -> load from disk via PIL (resolved relative to dataset_root)
      1. Float image [0, 1] -> scale to [0, 255] uint8
      2. CHW layout -> transpose to HWC
    """
    if isinstance(image, str):
        path = pathlib.Path(image)
        if not path.is_absolute() and dataset_root is not None:
            path = pathlib.Path(dataset_root) / path
        image = np.asarray(PILImage.open(path).convert("RGB"))
        return image

    image = np.asarray(image)

    if np.issubdtype(image.dtype, np.floating):
        image = (255 * image).astype(np.uint8)

    if image.shape[0] == 3:
        image = einops.rearrange(image, "c h w -> h w c")

    return image


@dataclasses.dataclass(frozen=True)
class BlockStackInputs(transforms.DataTransformFn):
    """Maps dataset columns -> pi0 model inputs for block stacking.

    Identical structure to CameraPoseInputs. The pi0 model architecture is
    agnostic to what state/action semantics are — it only cares about shapes.

    State is 7D EEF pose (pos + quat_wxyz) instead of 7D joint positions,
    but the dimensionality and input format are the same.
    """

    model_type: _model.ModelType = _model.ModelType.PI0
    dataset_root: str | None = None

    def __call__(self, data: dict) -> dict:
        base_image = _parse_image(data["observation/image"], dataset_root=self.dataset_root)

        inputs = {
            "state": data["observation/state"],
            "image": {
                "base_0_rgb": base_image,
                # No wrist cameras -> zero-fill both slots
                "left_wrist_0_rgb": np.zeros_like(base_image),
                "right_wrist_0_rgb": np.zeros_like(base_image),
            },
            "image_mask": {
                "base_0_rgb": np.True_,
                # Both wrist cameras masked out
                "left_wrist_0_rgb": np.False_,
                "right_wrist_0_rgb": np.False_,
            },
        }

        if "actions" in data:
            inputs["actions"] = data["actions"]

        if "prompt" in data:
            inputs["prompt"] = data["prompt"]

        return inputs


@dataclasses.dataclass(frozen=True)
class BlockStackOutputs(transforms.DataTransformFn):
    """Extracts 7D block stacking action from 24D model output.

    Action layout:
        [0:6] -> 6D EEF delta (dx, dy, dz, dax, day, daz)
        [6]   -> gripper command (open/close)
        [7:24] -> zero-padding (discarded)

    Returns dict with "actions" key: shape (num_action_steps, 7).
    pi0 outputs a chunk of 50 future actions; all 50 are sliced to 7D here.
    """

    def __call__(self, data: dict) -> dict:
        return {"actions": np.asarray(data["actions"][:, :7])}
