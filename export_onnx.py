#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the FAIR Noncommercial Research License.

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Iterable, Tuple
from urllib.parse import urlparse

import numpy as np
import torch
import torch.nn as nn

from eupe.hub.backbones import (
    eupe_convnext_base,
    eupe_convnext_small,
    eupe_convnext_tiny,
    eupe_vitb16,
    eupe_vits16,
    eupe_vitt16,
)


MODEL_FACTORIES = {
    "eupe_vitt16": eupe_vitt16,
    "vitt16": eupe_vitt16,
    "vit_t16": eupe_vitt16,
    "eupe_vits16": eupe_vits16,
    "vits16": eupe_vits16,
    "vit_s16": eupe_vits16,
    "eupe_vitb16": eupe_vitb16,
    "vitb16": eupe_vitb16,
    "vit_b16": eupe_vitb16,
    "eupe_convnext_tiny": eupe_convnext_tiny,
    "convnext_tiny": eupe_convnext_tiny,
    "convnext_t": eupe_convnext_tiny,
    "eupe_convnext_small": eupe_convnext_small,
    "convnext_small": eupe_convnext_small,
    "convnext_s": eupe_convnext_small,
    "eupe_convnext_base": eupe_convnext_base,
    "convnext_base": eupe_convnext_base,
    "convnext_b": eupe_convnext_base,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export a EUPE backbone to ONNX.")
    parser.add_argument(
        "--model",
        required=True,
        choices=sorted(MODEL_FACTORIES),
        help="Backbone name. Supports the torch.hub names from README and a few short aliases.",
    )
    parser.add_argument(
        "--weights",
        type=str,
        default=None,
        help="Checkpoint path, file:// URI, or remote URL. If omitted, the model is exported with random init.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Destination ONNX file.",
    )
    parser.add_argument(
        "--output-type",
        choices=("cls", "patch", "cls_patch"),
        default="cls",
        help="Which backbone feature(s) to expose in the ONNX graph.",
    )
    parser.add_argument("--batch-size", type=int, default=1, help="Dummy input batch size used during export.")
    parser.add_argument("--height", type=int, default=224, help="Dummy input height used during export.")
    parser.add_argument("--width", type=int, default=224, help="Dummy input width used during export.")
    parser.add_argument("--opset", type=int, default=18, help="ONNX opset version.")
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Device used to instantiate the model and trace the export.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Require the checkpoint keys to match the model exactly.",
    )
    parser.add_argument(
        "--skip-check",
        action="store_true",
        help="Skip optional ONNX structural validation after export.",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Run a numerical comparison between PyTorch and ONNXRuntime after export.",
    )
    parser.add_argument(
        "--verify-atol",
        type=float,
        default=1e-4,
        help="Absolute tolerance used by --verify.",
    )
    parser.add_argument(
        "--verify-rtol",
        type=float,
        default=1e-3,
        help="Relative tolerance used by --verify.",
    )
    return parser.parse_args()


def resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available in this environment.")
    return torch.device(device)


def is_url(path_or_url: str) -> bool:
    parsed = urlparse(path_or_url)
    return parsed.scheme in ("http", "https", "file")


def load_checkpoint(path_or_url: str):
    if is_url(path_or_url):
        return torch.hub.load_state_dict_from_url(path_or_url, map_location="cpu")
    return torch.load(path_or_url, map_location="cpu")


def looks_like_state_dict(value) -> bool:
    return isinstance(value, dict) and all(isinstance(k, str) for k in value.keys())


def maybe_strip_prefix(state_dict: Dict[str, torch.Tensor], prefix: str) -> Dict[str, torch.Tensor]:
    if state_dict and all(key.startswith(prefix) for key in state_dict):
        return {key[len(prefix) :]: value for key, value in state_dict.items()}
    return state_dict


def extract_state_dict(checkpoint) -> Dict[str, torch.Tensor]:
    if not looks_like_state_dict(checkpoint):
        raise TypeError("Checkpoint is not a state_dict-like object.")

    for key in ("state_dict", "model", "model_state_dict", "net"):
        candidate = checkpoint.get(key)
        if looks_like_state_dict(candidate):
            checkpoint = candidate
            break

    teacher = checkpoint.get("teacher")
    if looks_like_state_dict(teacher):
        checkpoint = teacher
    elif "teacher" in checkpoint and isinstance(checkpoint["teacher"], torch.nn.Module):
        checkpoint = checkpoint["teacher"].state_dict()

    checkpoint = maybe_strip_prefix(checkpoint, "module.")
    checkpoint = maybe_strip_prefix(checkpoint, "teacher.")
    return checkpoint


def load_weights(model: nn.Module, weights: str, strict: bool) -> None:
    checkpoint = load_checkpoint(weights)
    state_dict = extract_state_dict(checkpoint)
    missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=strict)
    if missing_keys:
        print(f"Missing keys: {missing_keys}")
    if unexpected_keys:
        print(f"Unexpected keys: {unexpected_keys}")
    if strict and (missing_keys or unexpected_keys):
        raise RuntimeError("Strict checkpoint loading failed.")


class OnnxExportWrapper(nn.Module):
    def __init__(self, model: nn.Module, output_type: str):
        super().__init__()
        self.model = model
        self.output_type = output_type

    @property
    def output_names(self) -> Tuple[str, ...]:
        if self.output_type == "cls":
            return ("cls_features",)
        if self.output_type == "patch":
            return ("patch_features",)
        return ("cls_features", "patch_features")

    def forward(self, x: torch.Tensor):
        if self.output_type == "cls":
            return self.model(x)

        features = self.model.forward_features(x)
        cls_features = features["x_norm_clstoken"]
        patch_features = features["x_norm_patchtokens"]

        if self.output_type == "patch":
            return patch_features
        return cls_features, patch_features


def build_model(model_name: str, weights: str | None, device: torch.device, strict: bool) -> nn.Module:
    factory = MODEL_FACTORIES[model_name]
    model = factory(pretrained=False)
    if weights:
        load_weights(model, weights, strict=strict)
    model.eval()
    model.to(device)
    return model


def build_dynamic_axes(output_names: Iterable[str]) -> Dict[str, Dict[int, str]]:
    dynamic_axes = {"input": {0: "batch"}}
    for output_name in output_names:
        dynamic_axes[output_name] = {0: "batch"}
        if output_name == "patch_features":
            dynamic_axes[output_name][1] = "tokens"
    return dynamic_axes


def prepare_export(
    args: argparse.Namespace,
) -> tuple[nn.Module, OnnxExportWrapper, torch.Tensor]:
    device = resolve_device(args.device)
    model = build_model(args.model, args.weights, device, strict=args.strict)
    wrapper = OnnxExportWrapper(model, args.output_type)
    example = torch.randn(args.batch_size, 3, args.height, args.width, device=device)
    return model, wrapper, example


def export_onnx(args: argparse.Namespace, wrapper: OnnxExportWrapper, example: torch.Tensor) -> Path:
    args.output.parent.mkdir(parents=True, exist_ok=True)

    with torch.inference_mode():
        torch.onnx.export(
            wrapper,
            example,
            args.output,
            export_params=True,
            do_constant_folding=True,
            input_names=["input"],
            output_names=list(wrapper.output_names),
            dynamic_axes=build_dynamic_axes(wrapper.output_names),
            opset_version=args.opset,
        )

    return args.output


def maybe_validate_onnx(path: Path, skip_check: bool) -> None:
    if skip_check:
        return

    try:
        import onnx
    except ImportError:
        print("onnx is not installed; skipping structural validation.")
        return

    model = onnx.load(path)
    onnx.checker.check_model(model)
    print("ONNX structural validation passed.")


def _ensure_tuple(outputs) -> Tuple[torch.Tensor, ...]:
    if isinstance(outputs, tuple):
        return outputs
    return (outputs,)


def verify_export(
    path: Path,
    wrapper: OnnxExportWrapper,
    example: torch.Tensor,
    atol: float,
    rtol: float,
) -> None:
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise RuntimeError("onnxruntime is required for --verify.") from exc

    with torch.inference_mode():
        torch_outputs = tuple(t.detach().cpu() for t in _ensure_tuple(wrapper(example)))

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    ort_outputs = session.run(None, {"input": example.detach().cpu().numpy()})

    if len(torch_outputs) != len(ort_outputs):
        raise RuntimeError(
            f"Output count mismatch: PyTorch={len(torch_outputs)} ONNXRuntime={len(ort_outputs)}."
        )

    for name, torch_output, ort_output in zip(wrapper.output_names, torch_outputs, ort_outputs):
        torch_np = torch_output.numpy()
        abs_diff = np.max(np.abs(torch_np - ort_output))
        rel_diff = np.max(np.abs(torch_np - ort_output) / np.maximum(np.abs(torch_np), 1e-12))
        if not np.allclose(torch_np, ort_output, atol=atol, rtol=rtol):
            raise RuntimeError(
                f"Verification failed for {name}: max_abs_diff={abs_diff:.6g}, max_rel_diff={rel_diff:.6g}, "
                f"atol={atol}, rtol={rtol}"
            )
        print(f"Verified {name}: max_abs_diff={abs_diff:.6g}, max_rel_diff={rel_diff:.6g}")


def main() -> int:
    args = parse_args()
    _, wrapper, example = prepare_export(args)
    output_path = export_onnx(args, wrapper, example)
    maybe_validate_onnx(output_path, skip_check=args.skip_check)
    if args.verify:
        verify_export(output_path, wrapper, example, atol=args.verify_atol, rtol=args.verify_rtol)
    print(f"Exported {args.model} to {output_path}")
    print(f"Input shape used during export: ({args.batch_size}, 3, {args.height}, {args.width})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
