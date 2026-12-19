English | [简体中文](./README_cn.md)

# SuperGlue Model Conversion

This document describes the conversion workflow for SuperGlue (`superglue_outdoor` and `superglue_indoor`) on SesameX NX-5000-D016-M and NX-3000-D008-M. Model conversion consists of three steps: Export Static 2-Stage ONNX → Prepare Calibration Data → Quantized Compilation with `bstnnx_run`.

## Published Models
| Model | Inputs | Output | Runtime Format |
| :--- | :--- | :--- | :--- |
| superglue_outdoor-part1 | `kpts0`, `kpts1`, `scores0`, `scores1`, `desc0`, `desc1`, `mask0`, `mask1` | `desc_out` (`1x256x2x512`, INT16) | `.bin` / `.meta` model package |
| superglue_outdoor-part2 | `desc` (`1x256x2x512`), `mask0`, `mask1` | `scores` (`1x1x512x512`, INT16) | `.bin` / `.meta` model package |
| superglue_indoor-part1 | `kpts0`, `kpts1`, `scores0`, `scores1`, `desc0`, `desc1`, `mask0`, `mask1` | `desc_out` (`1x256x2x512`, INT16) | `.bin` / `.meta` model package |
| superglue_indoor-part2 | `desc` (`1x256x2x512`), `mask0`, `mask1` | `scores` (`1x1x512x512`, INT16) | `.bin` / `.meta` model package |

## Three-Step Conversion Workflow

### Step 1: Export ONNX
Upstream implementation: [magicleap/SuperGluePretrainedNetwork](https://github.com/magicleap/SuperGluePretrainedNetwork).

See [LICENSE](../LICENSE) for this repository’s code license. The upstream public licenses for [SuperGlue](https://github.com/magicleap/SuperGluePretrainedNetwork/blob/master/LICENSE) and [SuperPoint](https://github.com/magicleap/SuperPointPretrainedNetwork/blob/master/LICENSE) limit use to eligible noncommercial research and restrict redistribution. Confirm separate authorization before commercial use or third-party distribution of the affected weights and derived models.

See the [asset list](./ASSETS.md) for local file names and SHA-256 digests.

The archived static-shape, NPU-optimized ONNX graphs and original PyTorch weights are stored under `assets/superglue/`:
- `superglue_outdoor_kpts_512_part1.onnx` / `superglue_outdoor_kpts_512_part2.onnx`
- `superglue_indoor_kpts_512_part1.onnx` / `superglue_indoor_kpts_512_part2.onnx`
- `superglue_outdoor.pth`, `superglue_indoor.pth`, `superpoint_v1.pth`

Key NPU-friendly graph transformations applied during export (mathematically exact FP32 equivalence, cosine similarity `1.000000`):
1. **Batch-packed 2D Attention**: Pairs image 0 and image 1 along `H=2` (`[1, 256, 2, 512]`), folding all `Conv1d + BN1d` into `Conv2d(1x1)` and running all 8 heads (`2x4`) in one batched op.
2. **Zero `DspTranspose` Rewrite**: Replaces `Transpose(0, 2, 1, 3)` inside multi-head attention with `Split + Reshape + Concat`, eliminating all 72 `DspTranspose` nodes.
3. **Residual-Stream SmoothQuant + CLE**: Migrates activation channel outliers across residual layers into weights while clamping weights `< 3.5` (below NX-5000-D016-M's INT8 weight ceiling).
4. **2-Stage Partition (`0..9`, `9..18`)**: Keeps each subgraph well within BSTNNX 8.3.1's 256-DAG hardware limit (~150 tasks/stage) and passes a single INT16 `desc` tensor (`512 KB`) across stages.

### Step 2: Prepare Calibration Data
1. For `part1`, prepare 115 representative HPatches calibration `.npy` samples (extracted by SuperPoint with `K=512`, normalized keypoints, and 20% random keypoint truncation with mask bias `-32.0`) under `./calibration_npys/superglue/{kpts0,kpts1,scores0,scores1,desc0,desc1,mask0,mask1}/`.
2. After compiling `part1`, generate `part2` `desc` calibration samples under `./calibration_npys/superglue_part2_{outdoor,indoor}/desc/` by running `part1` on the same 115 samples and applying `part1`'s INT16 output quantization scale (`0.000244140625`) so `part2` calibrates on exact hardware-matched intermediate activations.

### Step 3: Quantized Compilation with `bstnnx_run` (BSTNNX 8.3.1)
Run inside the BSTNNX 8.3.1 Docker container (matches NX-5000-D016-M and NX-3000-D008-M board runtime `libbsnnrt.so v0.13.0` / firmware `master-v8.0.0`):
```shell
cd conversion
# NX-5000-D016-M (replace configs/c1200/..._c1200.yaml with configs/a1000/..._a1000.yaml for NX-3000-D008-M)
bstnnx_run --config configs/c1200/superglue_outdoor_part1_c1200.yaml
# Generate ./calibration_npys/superglue_part2_outdoor/desc/ from part1 outputs
bstnnx_run --config configs/c1200/superglue_outdoor_part2_c1200.yaml

bstnnx_run --config configs/c1200/superglue_indoor_part1_c1200.yaml
# Generate ./calibration_npys/superglue_part2_indoor/desc/ from part1 outputs
bstnnx_run --config configs/c1200/superglue_indoor_part2_c1200.yaml
```

## Output Protocol
`part2` outputs the `1x1x512x512` raw similarity matrix `scores` (INT16, `scale=0.00390625`). Post-processing appends the learned dustbin score (`outdoor=4.41237974`, `indoor=2.34571481`), runs 20 Sinkhorn optimal transport iterations, and filters mutual nearest neighbors above `threshold=0.2`. Refer to `runtime/python/pybsnn_demo.py` and `runtime/cpp/src/sg_match.cpp`.

## Conversion Environment
The `bstnnx_run` compilation toolchain runs inside an x86 Docker container (`bsnn_tools:8.3.1`) and is not distributed with this repository. Please obtain the corresponding toolchain package through official channels.
