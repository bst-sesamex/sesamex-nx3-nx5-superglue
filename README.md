English | [简体中文](./README_cn.md)

# SuperGlue Model Guide

Supported platforms: **NX-3000-D008-M** and **NX-5000-D016-M**.

This directory provides deployment instructions for the SuperGlue sample, including model conversion, quantized model packages, runtime inference (Python & C++), and evaluation references.

## Overview
- Task: Image Feature Matching
- Paper: SuperGlue: Learning Feature Matching with Graph Neural Networks (CVPR 2020)
- Official Implementation: Magic Leap SuperGluePretrainedNetwork — https://github.com/magicleap/SuperGluePretrainedNetwork

See [LICENSE](./LICENSE) for this repository’s code license. The upstream public licenses for [SuperGlue](https://github.com/magicleap/SuperGluePretrainedNetwork/blob/master/LICENSE) and [SuperPoint](https://github.com/magicleap/SuperPointPretrainedNetwork/blob/master/LICENSE) limit use to eligible noncommercial research and restrict redistribution. Confirm separate authorization before commercial use or third-party distribution of the affected weights and derived models.
- Architecture on NX-5000-D016-M: 18-layer Attentional Graph Neural Network (9 alternating self/cross attention layers) split cleanly into two NPU stages (`part1`: layers 0–8, `part2`: layers 9–17 + final projection) with Residual-Stream SmoothQuant+CLE and zero `DspTranspose` nodes, paired with CPU Sinkhorn optimal transport (20 iterations) and mutual nearest-neighbor filtering.

## NPU inference benchmark

Each package runs with random inputs and batch size 1. After one warm-up, a monotonic clock on the board measures only `bsnn_run` and `bsnn_wait`. Input copies, explicit memory synchronization and CPU pre- and post-processing are excluded. Each of three rounds averages N calls. The reported latency is the median of the three round means. Equivalent FPS is 1000 divided by latency in milliseconds. For split models, each package contributes its independently measured latency once. This sum excludes inter-stage processing and repeated calls. It does not measure full task throughput.

| Model | Packages | NX-3000-D008-M (ms / FPS) | NX-5000-D016-M (ms / FPS) |
|---|---:|---:|---:|
| `superglue_indoor` | 2 | 173.889 / 5.75 ([1](benchmarks/a1000/superglue_indoor-part1-a1000/performance.md) [2](benchmarks/a1000/superglue_indoor-part2-a1000/performance.md)) | 134.735 / 7.42 ([1](benchmarks/c1200/superglue_indoor-part1-c1200/performance.md) [2](benchmarks/c1200/superglue_indoor-part2-c1200/performance.md)) |
| `superglue_outdoor` | 2 | 173.666 / 5.76 ([1](benchmarks/a1000/superglue_outdoor-part1-a1000/performance.md) [2](benchmarks/a1000/superglue_outdoor-part2-a1000/performance.md)) | 134.549 / 7.43 ([1](benchmarks/c1200/superglue_outdoor-part1-c1200/performance.md) [2](benchmarks/c1200/superglue_outdoor-part2-c1200/performance.md)) |

Numbered links lead to individual reports. See [test conditions and reproduction commands](./evaluator/README.md).

The following demo measurements are separate references. Accuracy results are from earlier evaluations. This benchmark measured performance only. The earlier two-stage latency includes the CPU bridge and some memory synchronization.

## Supported Models
| Model | Input Size | Task |
| :--- | :--- | :--- |
| superglue_outdoor (part1 + part2) | kpts0/kpts1 `2x512`<br>scores0/scores1 `1x512`<br>desc0/desc1 `256x512`<br>mask0/mask1 `512` | Image Feature Matching |
| superglue_indoor (part1 + part2) | kpts0/kpts1 `2x512`<br>scores0/scores1 `1x512`<br>desc0/desc1 `256x512`<br>mask0/mask1 `512` | Image Feature Matching |

## Directory Structure
```text
.
├── conversion/                   # Model conversion configs, ONNX assets, and instructions
├── evaluator/                    # Accuracy / performance evaluation notes (HPatches & board)
├── model/                        # Compiled NX-5000-D016-M (c1200/) and NX-3000-D008-M (a1000/) BSNN model packages (part1 + part2)
├── runtime/cpp/                  # C++ inference (source, CMakeLists.txt, build.sh [c1200|a1000], run_demo.sh)
├── runtime/prebuild/             # Prebuilt AArch64 binaries (superglue-c1200, superglue-a1000)
├── runtime/python/               # PyBSNN Python inference (pybsnn_demo.py)
└── test_data/                    # Test images, SGF1 feature files, and on-device output images
```

## Quick start

Copy the repository to the target board with its directory structure and executable permissions intact. Use `a1000` for NX-3000-D008-M and `c1200` for NX-5000-D016-M. The board needs libbsnnrt 0.13.0. The Python examples also require PyBSNN for the installed image, NumPy and OpenCV. Run each example separately from the repository root on the board.

### Python

```bash
(cd runtime/python && python3 pybsnn_demo.py outdoor)
(cd runtime/python && python3 pybsnn_demo.py indoor)
```

### C++

Skip compilation when using the supplied binaries. The launcher selects the package for the detected board.

```bash
(cd runtime/cpp && bash run_demo.sh outdoor --save 1)
```

### Optional host cross-compilation

From the repository root in the SDK container supplied for the target board, choose one command for that platform.

```bash
# NX-5000-D016-M
(cd runtime/cpp && source /opt/bstos/c1200-jammy-arm64-sdk/environment-setup-sdk && bash build.sh c1200)
# NX-3000-D008-M
(cd runtime/cpp && source /opt/bstos/a1000b-jammy-arm64-sdk/environment-setup-sdk && bash build.sh a1000)
```

Deploy the resulting binary from `runtime/prebuild/` with the repository, including `model/`, `test_data/` and runtime dependencies. Run the C++ example above on the board.

See `test_data/` for test inputs and reference outputs.

## Result Image Paths
- `test_data/superglue_outdoor_inferresult.jpg`: On-device C++ output for `superglue_outdoor` (248 matched keypoint pairs).
- `test_data/superglue_indoor_inferresult.jpg`: On-device C++ output for `superglue_indoor` (288 matched keypoint pairs).

## Evaluation Notes
See `evaluator/README.md` for full HPatches accuracy (FP32 vs. NX-5000-D016-M/NX-3000-D008-M PTQ) and NX-5000-D016-M / NX-3000-D008-M performance benchmarks.
