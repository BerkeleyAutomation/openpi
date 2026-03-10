"""Block Stack Policy — pi0 input/output transforms for block stacking.

Data flow:
    LeRobot parquet → RepackTransform → BlockStackInputs → ModelTransform → pi0
    pi0 output → BlockStackOutputs → 7-D (6D EEF delta + 1D gripper)

Action layout (24D stored, 7D used):
    [0:6]   — 6D EEF delta (dx, dy, dz, dax, day, daz)
    [6]     — 1D gripper command (+1 close, -1 open)
    [7:24]  — zero padding (discarded)
"""

import dataclasses
import pathlib

import einops
import numpy as np
from PIL import Image

from openpi import transforms
from openpi.models import model as _model


def make_block_stack_example() -> dict:
    """Creates a random input example for smoke-testing the transform pipeline."""
    return {
        "observation/state": np.random.rand(7).astype(np.float32),
        "observation/image": np.random.randint(
            256, size=(480, 480, 3), dtype=np.uint8
        ),
        "prompt": "stack the red block on the green block",
    }


def _parse_image(image) -> np.ndarray:
    """Ensure image is uint8 HWC format."""
    image = np.asarray(image)
    if np.issubdtype(image.dtype, np.floating):
        image = (255 * image).astype(np.uint8)
    if image.shape[0] == 3:
        image = einops.rearrange(image, "c h w -> h w c")
    return image


@dataclasses.dataclass(frozen=True)
class BlockStackInputs(transforms.DataTransformFn):
    """Maps dataset columns -> pi0 model inputs.

    Single camera (no wrist image) -> wrist slots zeroed + masked out.
    State is 7-D EEF pose (pos + quat_wxyz).
    """

    model_type: _model.ModelType = _model.ModelType.PI0
    dataset_root: str = ""

    def __call__(self, data: dict) -> dict:
        # Load image from disk if it's a relative path string
        img_val = data["observation/image"]
        if isinstance(img_val, str):
            full_path = pathlib.Path(self.dataset_root) / img_val
            img_val = np.array(Image.open(full_path))
        base_image = _parse_image(img_val)

        inputs = {
            "state": data["observation/state"],
            "image": {
                "base_0_rgb": base_image,
                "left_wrist_0_rgb": np.zeros_like(base_image),
                "right_wrist_0_rgb": np.zeros_like(base_image),
            },
            "image_mask": {
                "base_0_rgb": np.True_,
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
    """Extracts 7-D action from 24-D model output.

    Action layout:
        [0:6] -> 6D EEF delta (dx, dy, dz, dax, day, daz)
        [6]   -> gripper command (+1 close, -1 open)
        [7:24] -> zero padding (discarded)

    Returns dict with "actions" key: shape (num_action_steps, 7).
    """

    def __call__(self, data: dict) -> dict:
        return {"actions": np.asarray(data["actions"][:, :7])}
