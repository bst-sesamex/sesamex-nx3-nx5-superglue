English | [简体中文](./README_cn.md)

# SuperGlue Model Evaluation

## NPU inference benchmark

2026-12-18 · libbsnnrt 0.13.0 · firmware master-v8.0.0 · automatic engine selection.

| Board | System | Kernel | bstnpu driver |
|---|---|---|---|
| NX-3000-D008-M | 2.1.0_20261117-001338_371859 | 5.10.59+2.0.0-rt52 | 0.1.5 |
| NX-5000-D016-M | V2.1.1_20261210-224245_391612 | 6.1.64-rt17 | 0.2.3 |

Each package runs with random inputs and batch size 1. After one warm-up, a monotonic clock on the board measures only `bsnn_run` and `bsnn_wait`. Input copies, explicit memory synchronization and CPU pre- and post-processing are excluded. Each of three rounds averages N calls. The reported latency is the median of the three round means. Equivalent FPS is 1000 divided by latency in milliseconds. For split models, each package contributes its independently measured latency once. This sum excludes inter-stage processing and repeated calls. It does not measure full task throughput.

An independent two-call probe sets N to 50 below 15 ms, 20 from 15 to under 80 ms, 8 from 80 to under 300 ms, or 3 at 300 ms and above. Single-package rates use unrounded latency. Split estimates add the reported millisecond values. A separate stability test runs for at least five seconds and counts calls by completion status. Numbered links lead to the reports. Timing does not verify accuracy.

| Model | Packages | NX-3000-D008-M (ms / FPS) | NX-5000-D016-M (ms / FPS) |
|---|---:|---:|---:|
| `superglue_indoor` | 2 | 173.889 / 5.75 ([1](../benchmarks/a1000/superglue_indoor-part1-a1000/performance.md) [2](../benchmarks/a1000/superglue_indoor-part2-a1000/performance.md)) | 134.735 / 7.42 ([1](../benchmarks/c1200/superglue_indoor-part1-c1200/performance.md) [2](../benchmarks/c1200/superglue_indoor-part2-c1200/performance.md)) |
| `superglue_outdoor` | 2 | 173.666 / 5.76 ([1](../benchmarks/a1000/superglue_outdoor-part1-a1000/performance.md) [2](../benchmarks/a1000/superglue_outdoor-part2-a1000/performance.md)) | 134.549 / 7.43 ([1](../benchmarks/c1200/superglue_outdoor-part1-c1200/performance.md) [2](../benchmarks/c1200/superglue_outdoor-part2-c1200/performance.md)) |

### Reproduce on the board

Install g++ with C++17 support and the libbsnnrt and libbsrpc development files on the board. Start Bash at the repository root and select the target platform.

```bash
CHIP=c1200  # NX-5000-D016-M: c1200, NX-3000-D008-M: a1000
sh tools/bench/build.sh
for pkg in model/"$CHIP"/*/; do
    [ -f "$pkg/weights.bin" ] || continue
    printf "%s\n" "$pkg"
    sh tools/benchmark.sh "$pkg" || break
done
```

> The following demo measurements are separate references. Accuracy results are from earlier evaluations. This benchmark measured performance only. The earlier two-stage latency includes the CPU bridge and some memory synchronization.

This directory documents the performance and accuracy evaluation protocols and measured results for SuperGlue (`superglue_outdoor` and `superglue_indoor`) on SesameX NX-5000-D016-M and NX-3000-D008-M.

## Prerequisites
- Board: NX-5000-D016-M or NX-3000-D008-M, with `libbsnnrt.so` (`v0.13.0`, firmware `master-v8.0.0`) installed on the system.
- Python 3 + `pybsnn` (installed on board).
- For accuracy evaluation: HPatches Sequences dataset (`hpatches-sequences-release`), SuperPoint (`superpoint_v1.pth`), OpenCV (`cv2.findHomography`), and ONNX Runtime / BSTNNX evaluator.

## Dataset & Split Protocol
- Evaluation dataset: Official HPatches Sequences (`108` valid homography scenes × 5 pairs = `540` image pairs, excluding high-resolution >1200px scenes per SuperGlue/LightGlue convention; short-side resized to `480`, SuperPoint `K=512`, `detection_threshold=0.0`, `nms_radius=3`).
- Strict scene-disjoint split (`seed=0`, `calib_ratio=0.2`):
  - **Calibration set**: `23` scenes (`115` pairs, with 20% random keypoint truncation in `[384, 512)` to calibrate mask paths).
  - **Held-out test set**: `85` scenes (`425` pairs, completely disjoint from calibration).
- Matching & Homography protocol: Sinkhorn optimal transport (`20` iterations, `match_threshold=0.2`, learned dustbin `outdoor=4.41237974`, `indoor=2.34571481`), DLT homography and OpenCV RANSAC homography (`ransacReprojThreshold=0.5 px`).
- Quick single-pair verification inputs: `../test_data/` (`feat0.bin`, `feat1.bin`, `image0_prepared.png`, `image1_prepared.png`).

## Usage
Start at the repository root on the board. The example uses the supplied image pair and features. Set `CHIP` to `a1000` on NX-3000-D008-M.

```bash
CHIP=c1200
for variant in outdoor indoor; do
    (cd runtime/python && python3 pybsnn_demo.py "$variant")
    (cd runtime/cpp && sh run_demo.sh "$CHIP" "$variant" --warmup 3 --loop 15 --save 1)
done
```

## Performance Benchmark (Aura C1200)
Test conditions: NX-5000-D016-M (`libbsnnrt.so v0.13.0`, `fw master-v8.0.0`, default auto engine). Per-stage standalone FPS is measured by `bsnn_sample_internal` (5 queued iterations / `-p 1 -l 10` sync); 2-stage chained latency is the median of 15 post-warmup C++ `run+wait` calls (`part1 + bridge + part2`), excluding pre/post-processing.

| Model | Input Size | Standalone Stage FPS (Queue / Sync) | Chained NPU FPS | Chained NPU Latency | CPU Post (Sinkhorn 20 iters) | E2E Latency (FPS) | CMA Memory |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| superglue_outdoor-part1 | `2x512`, `1x512`, `256x512`, `512` (×2) | 14.88 / 14.66 | — | 67.61 ms | — | — | 0.05 GB |
| superglue_outdoor-part2 | `256x2x512`, `512` (×2) | 14.85 / 14.66 | — | 67.55 ms | — | — | 0.05 GB |
| **superglue_outdoor (2-stage)** | **512 kpts** | — | **7.38** (PyBSNN: 7.07) | **135.55 ms** (bridge 0.49 ms) | 82.64 ms | 218.69 ms (4.57 FPS) | **0.10 GB** |
| superglue_indoor-part1 | `2x512`, `1x512`, `256x512`, `512` (×2) | 14.75 / 14.66 | — | 67.53 ms | — | — | 0.05 GB |
| superglue_indoor-part2 | `256x2x512`, `512` (×2) | 14.81 / 14.59 | — | 67.64 ms | — | — | 0.05 GB |
| **superglue_indoor (2-stage)** | **512 kpts** | — | **7.37** (PyBSNN: 7.08) | **135.64 ms** (bridge 0.49 ms) | 83.31 ms | 219.44 ms (4.56 FPS) | **0.10 GB** |

## Performance Benchmark (Kalos A1000)
Test conditions: NX-3000-D008-M (`libbsnnrt.so v0.13.0`, `fw master-v8.0.0`, default auto engine). Per-stage standalone FPS is measured by `bsnn_sample_internal` (5 queued iterations / `-p 1 -l 5` sync); 2-stage chained latency is the median of 5 post-warmup C++ `run+wait` calls (`part1 + bridge + part2`), excluding pre/post-processing.

| Model | Input Size | Standalone Stage FPS (Queue / Sync) | Chained NPU FPS | Chained NPU Latency | CPU Post (Sinkhorn 20 iters) | E2E Latency (FPS) | CMA Memory |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| superglue_outdoor-part1 | `2x512`, `1x512`, `256x512`, `512` (×2) | 17.31 / 11.16 | — | 88.26 ms | — | — | 0.05 GB |
| superglue_outdoor-part2 | `256x2x512`, `512` (×2) | 17.69 / 11.10 | — | 88.44 ms | — | — | 0.05 GB |
| **superglue_outdoor (2-stage)** | **512 kpts** | — | **5.62** (PyBSNN: 4.88) | **177.82 ms** (bridge 0.97 ms) | 464.60 ms | 644.12 ms (1.55 FPS) | **0.10 GB** |
| superglue_indoor-part1 | `2x512`, `1x512`, `256x512`, `512` (×2) | 17.42 / 11.19 | — | 88.80 ms | — | — | 0.05 GB |
| superglue_indoor-part2 | `256x2x512`, `512` (×2) | 17.21 / 11.13 | — | 88.52 ms | — | — | 0.05 GB |
| **superglue_indoor (2-stage)** | **512 kpts** | — | **5.61** (PyBSNN: 4.90) | **178.27 ms** (bridge 0.96 ms) | 465.76 ms | 647.43 ms (1.54 FPS) | **0.10 GB** |

## Accuracy Benchmark (HPatches Held-Out Test Set, 425 Pairs)

### `superglue_outdoor` (FP32 ONNX vs. C1200 & A1000 PTQ)
| Metric | Float ONNX (FP32) | NX-5000-D016-M PTQ (2-Stage, 8.3.1) | NX-3000-D008-M PTQ (2-Stage, 8.3.1) | Delta (NX-3000-D008-M vs FP32) |
| :--- | :--- | :--- | :--- | :--- |
| DLT AUC @1/3/5 px | 29.24 / 61.45 / 72.96% | 17.00 / 50.05 / 64.15% | 16.28 / 49.13 / 63.75% | -12.96 / -12.32 / -9.21% |
| RANSAC AUC @1/3/5 px | 33.66 / 56.09 / 67.91% | 31.78 / 53.86 / 65.87% | 31.74 / 53.32 / 66.05% | -1.92 / -2.77 / -1.86% |
| **`ransac_mAA`** | **52.55%** | **50.50%** | **50.37%** | **-2.18%** |
| Mean / Median matches | 276.7 / 284.0 | 264.5 / 271.0 | 268.8 / 275.0 | -7.9 / -9.0 |
| Median prec@1px / prec@3px | 36.19% / 93.88% | 33.56% / 84.50% | 33.21% / 84.78% | -2.98% / -9.10% |
| Median RANSAC inliers | 62.0 (22.71%) | 53.0 (21.14%) | 56.0 (21.13%) | -6.0 (-1.58%) |
| Stage 1300 HW Cosine Similarity | 1.0000 | `0.9951` (p1) / `0.9552` (p2) | `0.9951` (p1) / `0.9437` (p2) | — |

### `superglue_indoor` (FP32 ONNX vs. C1200 & A1000 PTQ)
| Metric | Float ONNX (FP32) | NX-5000-D016-M PTQ (2-Stage, 8.3.1) | NX-3000-D008-M PTQ (2-Stage, 8.3.1) | Delta (NX-3000-D008-M vs FP32) |
| :--- | :--- | :--- | :--- | :--- |
| DLT AUC @1/3/5 px | 10.49 / 35.66 / 48.98% | 6.99 / 32.85 / 47.37% | 8.32 / 33.44 / 47.56% | -2.17 / -2.22 / -1.42% |
| RANSAC AUC @1/3/5 px | 32.38 / 54.48 / 65.40% | 32.25 / 53.01 / 64.35% | 31.68 / 53.19 / 64.95% | -0.70 / -1.29 / -0.45% |
| **`ransac_mAA`** | **50.75%** | **49.87%** | **49.94%** | **-0.81%** |
| Mean / Median matches | 316.9 / 329.0 | 317.9 / 331.0 | 313.5 / 325.0 | -3.4 / -4.0 |
| Median prec@1px / prec@3px | 29.28% / 77.36% | 28.49% / 74.79% | 29.01% / 75.49% | -0.27% / -1.87% |
| Median RANSAC inliers | 59.0 (18.70%) | 58.0 (18.01%) | 58.0 (18.29%) | -1.0 (-0.41%) |
| Stage 1300 HW Cosine Similarity | 1.0000 | `0.9956` (p1) / `0.9976` (p2) | `0.9957` (p1) / `0.9974` (p2) | — |

## Verification Summary
- C++ and Python (`pybsnn_demo.py`) produce bit-consistent match counts on the bundled demo pair: NX-5000-D016-M (`248` outdoor / `288` indoor) and NX-3000-D008-M (`241` outdoor / `282` indoor).
