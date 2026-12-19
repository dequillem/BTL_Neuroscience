#!/usr/bin/env python3
"""Load the exact MedicalNet ResNet-18 encoder from the original notebook.

Architecture:
- 3D ResNet-18
- Shortcut A
- Dilation 2/4 in layers 3/4
- Encoder only, no segmentation decoder
- Adaptive average pooling -> 512D embedding

Checkpoint loading is CPU-first, SHA256-verified and strict.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


EXPECTED_CHECKPOINT_SHA256 = (
    "61224f9317fcce873366deb3703183e92"
    "cc47325b726b69691b33536244e10f4"
)

EXPECTED_ENCODER_KEYS = 102
EMBEDDING_DIM = 512

ENCODER_PREFIXES = (
    "conv1.",
    "bn1.",
    "layer1.",
    "layer2.",
    "layer3.",
    "layer4.",
)


def default_checkpoint_path() -> Path:
    repo_root = Path(__file__).resolve().parents[2]
    return (
        repo_root
        / "results"
        / "pretrained_weights"
        / "resnet_18_23dataset.pth"
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as stream:
        for chunk in iter(
            lambda: stream.read(8 * 1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


class MedicalNetBasicBlock(nn.Module):
    """BasicBlock with MedicalNet shortcut A."""

    expansion = 1

    def __init__(
        self,
        inplanes: int,
        planes: int,
        stride: int = 1,
        dilation: int = 1,
        downsample: bool = False,
    ) -> None:
        super().__init__()

        self.conv1 = nn.Conv3d(
            inplanes,
            planes,
            kernel_size=3,
            stride=stride,
            padding=dilation,
            dilation=dilation,
            bias=False,
        )
        self.bn1 = nn.BatchNorm3d(planes)
        self.relu = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv3d(
            planes,
            planes,
            kernel_size=3,
            stride=1,
            padding=dilation,
            dilation=dilation,
            bias=False,
        )
        self.bn2 = nn.BatchNorm3d(planes)

        self.stride = stride
        self.downsample = downsample
        self.dilation = dilation

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample:
            residual = F.avg_pool3d(
                residual,
                kernel_size=1,
                stride=self.stride,
            )

            channel_diff = out.size(1) - residual.size(1)
            if channel_diff < 0:
                raise RuntimeError("Invalid shortcut channel dimensions.")

            if channel_diff > 0:
                zero_padding = residual.new_zeros(
                    residual.size(0),
                    channel_diff,
                    *residual.shape[2:],
                )
                residual = torch.cat(
                    [residual, zero_padding],
                    dim=1,
                )

        out = out + residual
        return self.relu(out)


class MedicalNetResNet18Encoder(nn.Module):
    """Notebook-compatible encoder returning a 512D embedding."""

    def __init__(self) -> None:
        super().__init__()

        self.inplanes = 64

        self.conv1 = nn.Conv3d(
            1,
            64,
            kernel_size=7,
            stride=2,
            padding=3,
            bias=False,
        )
        self.bn1 = nn.BatchNorm3d(64)
        self.relu = nn.ReLU(inplace=True)

        self.maxpool = nn.MaxPool3d(
            kernel_size=3,
            stride=2,
            padding=1,
        )

        self.layer1 = self._make_layer(64, 2)
        self.layer2 = self._make_layer(128, 2, stride=2)
        self.layer3 = self._make_layer(
            256, 2, stride=1, dilation=2
        )
        self.layer4 = self._make_layer(
            512, 2, stride=1, dilation=4
        )

    def _make_layer(
        self,
        planes: int,
        blocks: int,
        stride: int = 1,
        dilation: int = 1,
    ) -> nn.Sequential:
        downsample = (
            stride != 1 or self.inplanes != planes
        )

        layers = [
            MedicalNetBasicBlock(
                self.inplanes,
                planes,
                stride=stride,
                dilation=dilation,
                downsample=downsample,
            )
        ]

        self.inplanes = planes

        for _ in range(1, blocks):
            layers.append(
                MedicalNetBasicBlock(
                    self.inplanes,
                    planes,
                    stride=1,
                    dilation=dilation,
                    downsample=False,
                )
            )

        return nn.Sequential(*layers)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feature_map = self.forward_features(x)

        embedding = F.adaptive_avg_pool3d(
            feature_map,
            output_size=(1, 1, 1),
        )

        return embedding.flatten(1)


def extract_encoder_state(
    checkpoint_object: Any,
) -> dict[str, torch.Tensor]:
    if (
        isinstance(checkpoint_object, dict)
        and isinstance(checkpoint_object.get("state_dict"), dict)
    ):
        raw_state = checkpoint_object["state_dict"]

    elif (
        isinstance(checkpoint_object, dict)
        and isinstance(checkpoint_object.get("model_state_dict"), dict)
    ):
        raw_state = checkpoint_object["model_state_dict"]

    else:
        raw_state = checkpoint_object

    if not isinstance(raw_state, dict):
        raise TypeError("Checkpoint has no recognized state dictionary.")

    normalized: dict[str, torch.Tensor] = {}

    for key, value in raw_state.items():
        if not isinstance(key, str) or not torch.is_tensor(value):
            raise TypeError("Unexpected checkpoint entry.")

        new_key = key[7:] if key.startswith("module.") else key

        if new_key in normalized:
            raise ValueError("Duplicate key after prefix normalization.")

        normalized[new_key] = value

    encoder_state = {
        key: value
        for key, value in normalized.items()
        if key.startswith(ENCODER_PREFIXES)
    }

    other_keys = [
        key
        for key in normalized
        if not key.startswith(ENCODER_PREFIXES)
    ]

    if len(encoder_state) != EXPECTED_ENCODER_KEYS:
        raise RuntimeError(
            f"Expected {EXPECTED_ENCODER_KEYS} encoder keys; "
            f"received {len(encoder_state)}."
        )

    if other_keys:
        raise RuntimeError(
            "Checkpoint contains unexpected non-encoder keys."
        )

    return encoder_state


def load_medicalnet_encoder(
    checkpoint_path: str | Path | None = None,
    device: str | torch.device = "cpu",
) -> tuple[MedicalNetResNet18Encoder, dict[str, Any]]:
    """Verify checkpoint, strictly load encoder, freeze and return it."""

    path = (
        Path(checkpoint_path)
        if checkpoint_path is not None
        else default_checkpoint_path()
    )

    if not path.is_file():
        raise FileNotFoundError("MedicalNet checkpoint was not found.")

    observed_hash = sha256_file(path)

    if observed_hash.lower() != EXPECTED_CHECKPOINT_SHA256:
        raise RuntimeError("MedicalNet checkpoint SHA256 mismatch.")

    requested_device = torch.device(device)

    if requested_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")

    # Safe CPU-first load.
    checkpoint_object = torch.load(
        path,
        map_location="cpu",
        weights_only=True,
    )

    encoder_state = extract_encoder_state(checkpoint_object)

    model = MedicalNetResNet18Encoder()
    model_state = model.state_dict()

    if len(model_state) != EXPECTED_ENCODER_KEYS:
        raise RuntimeError("Encoder architecture key count mismatch.")

    missing = set(model_state) - set(encoder_state)
    unexpected = set(encoder_state) - set(model_state)

    shape_mismatch = [
        key
        for key in set(model_state) & set(encoder_state)
        if model_state[key].shape != encoder_state[key].shape
    ]

    if missing or unexpected or shape_mismatch:
        raise RuntimeError(
            "Strict encoder mapping failed: "
            f"missing={len(missing)}, "
            f"unexpected={len(unexpected)}, "
            f"shape_mismatch={len(shape_mismatch)}."
        )

    model.load_state_dict(
        encoder_state,
        strict=True,
    )

    model.to(requested_device)
    model.eval()

    for parameter in model.parameters():
        parameter.requires_grad_(False)

    metadata = {
        "architecture": "MedicalNet 3D ResNet-18 encoder",
        "shortcut": "A",
        "embedding_dim": EMBEDDING_DIM,
        "state_dict_keys": EXPECTED_ENCODER_KEYS,
        "checkpoint_sha256": observed_hash,
        "device": str(requested_device),
        "frozen": True,
        "eval_mode": True,
    }

    return model, metadata


def run_synthetic_test(
    model: MedicalNetResNet18Encoder,
    device: str | torch.device,
) -> dict[str, Any]:
    """Run a small synthetic test; never loads MRI data."""

    torch.manual_seed(20261218)

    dummy = torch.randn(
        1, 1, 32, 32, 32,
        dtype=torch.float32,
        device=device,
    )

    with torch.inference_mode():
        feature_map = model.forward_features(dummy)
        embedding = model(dummy)

    if tuple(embedding.shape) != (1, EMBEDDING_DIM):
        raise RuntimeError("Synthetic embedding shape mismatch.")

    if not torch.isfinite(embedding).all().item():
        raise RuntimeError("Synthetic embedding contains non-finite values.")

    return {
        "input_shape": tuple(dummy.shape),
        "feature_map_shape": tuple(feature_map.shape),
        "embedding_shape": tuple(embedding.shape),
        "embedding_finite": True,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Verify and load the MedicalNet encoder."
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=default_checkpoint_path(),
    )
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default="cpu",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run synthetic forward test only; no MRI is loaded.",
    )

    args = parser.parse_args()

    if not args.self_test:
        parser.error("Use --self-test for standalone validation.")

    model, metadata = load_medicalnet_encoder(
        args.checkpoint,
        device=args.device,
    )

    test_result = run_synthetic_test(model, args.device)

    print("Checkpoint SHA256: PASS")
    print("Encoder keys:", metadata["state_dict_keys"])
    print("Strict loading: PASS")
    print("Model eval mode:", metadata["eval_mode"])
    print("All parameters frozen:", metadata["frozen"])
    print("Execution device:", metadata["device"])
    print("Synthetic input:", test_result["input_shape"])
    print("Feature map:", test_result["feature_map_shape"])
    print("Embedding:", test_result["embedding_shape"])
    print("Finite embedding: PASS")
    print("MRI data loaded: NO")
    print("MEDICALNET LOADER SELF-TEST: PASS")

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print("MEDICALNET LOADER STATUS: FAIL", type(exc).__name__)
        raise SystemExit(2)