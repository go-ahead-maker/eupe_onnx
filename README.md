# EUPE ONNX Export

This repository now includes a helper script to export EUPE backbones to ONNX:

- [`export_onnx.py`](/Users/reckin22/Desktop/Code/codex/EUPE/export_onnx.py)

The script was written against the actual backbone implementations under `eupe/models` and the model factory functions in `eupe/hub/backbones.py`.

## What the script does

- Builds a EUPE backbone directly from the local repository code
- Loads weights from a local `.pth` file, `file://` URI, or remote URL
- Exports the model to ONNX
- Optionally runs ONNX structural validation
- Optionally compares PyTorch and ONNXRuntime outputs to verify numerical consistency

## Supported models

- `eupe_vitt16`
- `eupe_vits16`
- `eupe_vitb16`
- `eupe_convnext_tiny`
- `eupe_convnext_small`
- `eupe_convnext_base`

Short aliases such as `vits16` and `convnext_small` are also supported.

## Default export behavior

By default, the script exports the backbone `CLS` feature output:

- ViT: `x_norm_clstoken`
- ConvNeXt: pooled class-style backbone feature returned by `forward()`

You can also export:

- `--output-type patch`: patch tokens only
- `--output-type cls_patch`: both CLS and patch features

## Requirements

At minimum:

- `torch`

Optional but recommended:

- `onnx` for ONNX structural checking
- `onnxruntime` for numerical verification with `--verify`

Example:

```bash
pip install torch onnx onnxruntime
```

## Basic usage

Export a ViT model:

```bash
cd /Users/reckin22/Desktop/Code/codex/EUPE

python export_onnx.py \
  --model eupe_vits16 \
  --weights /path/to/eupe_vits16.pth \
  --output /path/to/eupe_vits16.onnx
```

Export a ConvNeXt model:

```bash
python export_onnx.py \
  --model eupe_convnext_small \
  --weights /path/to/eupe_convnext_small.pth \
  --output /path/to/eupe_convnext_small.onnx
```

Export CLS and patch features together:

```bash
python export_onnx.py \
  --model eupe_vitb16 \
  --weights /path/to/eupe_vitb16.pth \
  --output /path/to/eupe_vitb16.onnx \
  --output-type cls_patch
```

## Verify the exported ONNX model

To compare PyTorch and ONNXRuntime outputs:

```bash
python export_onnx.py \
  --model eupe_vits16 \
  --weights /path/to/eupe_vits16.pth \
  --output /path/to/eupe_vits16.onnx \
  --verify
```

You can adjust the verification tolerance if needed:

```bash
python export_onnx.py \
  --model eupe_vits16 \
  --weights /path/to/eupe_vits16.pth \
  --output /path/to/eupe_vits16.onnx \
  --verify \
  --verify-atol 1e-4 \
  --verify-rtol 1e-3
```

## Common options

- `--model`: model name to export
- `--weights`: checkpoint path or URL
- `--output`: output `.onnx` file path
- `--output-type`: `cls`, `patch`, or `cls_patch`
- `--batch-size`: dummy input batch size for export
- `--height`: dummy input height
- `--width`: dummy input width
- `--device`: `auto`, `cpu`, or `cuda`
- `--opset`: ONNX opset version, default is `18`
- `--strict`: require exact checkpoint key matching
- `--skip-check`: skip ONNX structural validation
- `--verify`: compare PyTorch and ONNXRuntime outputs after export

## Notes

- The export uses a dummy input with shape `(batch_size, 3, height, width)`.
- Batch is exported as a dynamic dimension.
- For patch outputs, the token dimension is also marked dynamic.
- If `torch` is missing, the script cannot run.
- If `onnx` is missing, export still works but structural validation is skipped.
- If `onnxruntime` is missing, export still works but `--verify` will fail until it is installed.
