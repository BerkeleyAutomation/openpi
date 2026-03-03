"""Camera Pose Policy — pi0 input/output transforms for camera extrinsic prediction.

Copy into: dependencies/openpi/src/openpi/policies/camera_pose_policy.py

This file defines how data flows INTO and OUT OF the pi0 model for the
camera-pose prediction task. Modeled after openpi's LIBERO policy:
    src/openpi/policies/libero_policy.py

Data flow:
    LeRobot parquet → RepackTransform → CameraPoseInputs → ModelTransform → pi0
    pi0 output → CameraPoseOutputs → 9-D extrinsic (6D rot + 3D translation)
"""

import dataclasses
import pathlib

import einops
import numpy as np
import PIL.Image

from openpi import transforms
from openpi.models import model as _model


def make_camera_pose_example() -> dict:
    """Creates a random input example for smoke-testing the transform pipeline.

    Usage:
        example = make_camera_pose_example()
        transform = CameraPoseInputs()
        output = transform(example)
        print(output.keys())  # state, image, image_mask, actions, prompt
    """
    return {
        "observation/state": np.random.rand(7).astype(np.float32),
        "observation/image": np.random.randint(
            256, size=(480, 480, 3), dtype=np.uint8
        ),
        "prompt": "predict camera pose",
    }


@dataclasses.dataclass(frozen=True)
class LoadImageFromPath(transforms.DataTransformFn):
    """Load image files from disk for datasets that store paths instead of embedded images.

    Args:
        dataset_root: Base directory to resolve relative paths against.
        image_keys: Dataset keys whose values are file path strings to load.
    """

    dataset_root: str = ""
    image_keys: tuple[str, ...] = ("observation/image",)

    def __call__(self, data: dict) -> dict:
        result = dict(data)
        for key in self.image_keys:
            val = data.get(key)
            if isinstance(val, str):
                full_path = pathlib.Path(self.dataset_root) / val
                result[key] = np.array(PIL.Image.open(full_path).convert("RGB"), dtype=np.uint8)
        return result


def _parse_image(image) -> np.ndarray:
    """Ensure image is uint8 HWC format.

    Handles:
      1. Float image [0, 1] -> scale to [0, 255] uint8
      2. CHW layout -> transpose to HWC
    """
    image = np.asarray(image)

    if np.issubdtype(image.dtype, np.floating):
        image = (255 * image).astype(np.uint8)

    if image.shape[0] == 3:
        image = einops.rearrange(image, "c h w -> h w c")

    return image


@dataclasses.dataclass(frozen=True)
class CameraPoseInputs(transforms.DataTransformFn):
    """Maps dataset columns -> pi0 model inputs.

    Differences from LiberoInputs:
      - Single camera (no wrist image) -> wrist slots zeroed + masked out
      - State is 7-D joints (not 8-D like LIBERO)
      - No spatial augmentation allowed (breaks extrinsic labels)

    Args:
        dataset_root: Base directory to resolve relative image paths. Our sim
            dataset stores PNG paths (not embedded bytes) in the parquet, so
            this transform loads the image from disk when given a string path.
    """

    model_type: _model.ModelType = _model.ModelType.PI0
    dataset_root: str = ""

    def __call__(self, data: dict) -> dict:
        img_val = data["observation/image"]
        if isinstance(img_val, str):
            full_path = pathlib.Path(self.dataset_root) / img_val
            base_image = np.array(PIL.Image.open(full_path).convert("RGB"), dtype=np.uint8)
        else:
            base_image = _parse_image(img_val)

        inputs = {
            "state": data["observation/state"],
            "image": {
                "base_0_rgb": base_image,
                # No wrist cameras in our dataset -> zero-fill both slots
                "left_wrist_0_rgb": np.zeros_like(base_image),
                "right_wrist_0_rgb": np.zeros_like(base_image),
            },
            "image_mask": {
                "base_0_rgb": np.True_,
                # Both wrist cameras masked out (not present in our data)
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
class CameraPoseOutputs(transforms.DataTransformFn):
    """Extracts the 9-D camera extrinsic from the 24-D action output.

    Action layout:
        [0:6]  -> 6D rotation (first two rows of rotation matrix)
        [6:9]  -> 3D translation (camera position in robot frame)
        [9:24] -> zero-padding (discarded)
    """

    def __call__(self, data: dict) -> dict:
        # First 9 dims: 6D rotation + 3D translation
        # Dims 9:24 are zero-padding and discarded
        return {"actions": np.asarray(data["actions"][:, :9])}
