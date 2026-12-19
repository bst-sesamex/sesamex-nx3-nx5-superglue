English | [简体中文](./README_cn.md)

# SuperGlue Model Files

See [current performance](../README.md) and [the per-package protocol](../evaluator/README.md). The following demo measurements are separate references. Accuracy results are from earlier evaluations. This benchmark measured performance only. The earlier two-stage latency includes the CPU bridge and some memory synchronization.

All NX-5000-D016-M and NX-3000-D008-M model packages are compiled with BSTNNX 8.3.1 (`weight_perchannel_kl`, `kl` activation calibration, `accuracy_level: 2`) from the repository's bundled static 2-stage ONNX models under `conversion/assets/superglue/`.

- `c1200/superglue_outdoor-part1-c1200` / `a1000/superglue_outdoor-part1-a1000`: `superglue_outdoor-part1.ModelGraph.bin`, `.ModelGraph.bin.txt`, `.meta`, `.sdag.bin`, `weights.bin`
- `c1200/superglue_outdoor-part2-c1200` / `a1000/superglue_outdoor-part2-a1000`: `superglue_outdoor-part2.ModelGraph.bin`, `.ModelGraph.bin.txt`, `.meta`, `.sdag.bin`, `weights.bin`
- `c1200/superglue_indoor-part1-c1200` / `a1000/superglue_indoor-part1-a1000`: `superglue_indoor-part1.ModelGraph.bin`, `.ModelGraph.bin.txt`, `.meta`, `.sdag.bin`, `weights.bin`
- `c1200/superglue_indoor-part2-c1200` / `a1000/superglue_indoor-part2-a1000`: `superglue_indoor-part2.ModelGraph.bin`, `.ModelGraph.bin.txt`, `.meta`, `.sdag.bin`, `weights.bin`

## Inference Performance (Aura C1200)

Measured on NX-5000-D016-M (`libbsnnrt.so v0.13.0`, `fw master-v8.0.0`, default auto engine). Per-stage standalone FPS is from `bsnn_sample_internal` (5 queued iterations / `-p 1 -l 10` sync); 2-stage chained latency is the median of 15 post-warmup C++ `run+wait` iterations (`part1 + bridge + part2`), excluding pre/post-processing.

| Model | Standalone FPS (Queue / Sync) | Chained NPU FPS | Chained NPU Latency | CMA Memory |
| :--- | :--- | :--- | :--- | :--- |
| superglue_outdoor-part1 | 14.88 / 14.66 | — | 67.61 ms | 0.05 GB |
| superglue_outdoor-part2 | 14.85 / 14.66 | — | 67.55 ms | 0.05 GB |
| **superglue_outdoor (2-stage)** | — | **7.38** | **135.55 ms** (incl. 0.49 ms bridge) | **0.10 GB** |
| superglue_indoor-part1 | 14.75 / 14.66 | — | 67.53 ms | 0.05 GB |
| superglue_indoor-part2 | 14.81 / 14.59 | — | 67.64 ms | 0.05 GB |
| **superglue_indoor (2-stage)** | — | **7.37** | **135.64 ms** (incl. 0.49 ms bridge) | **0.10 GB** |

## Inference Performance (Kalos A1000)

Measured on NX-3000-D008-M (`libbsnnrt.so v0.13.0`, `fw master-v8.0.0`, default auto engine). Per-stage standalone FPS is from `bsnn_sample_internal` (5 queued iterations / `-p 1 -l 5` sync); 2-stage chained latency is the median of 5 post-warmup C++ `run+wait` iterations (`part1 + bridge + part2`), excluding pre/post-processing.

| Model | Standalone FPS (Queue / Sync) | Chained NPU FPS | Chained NPU Latency | CMA Memory |
| :--- | :--- | :--- | :--- | :--- |
| superglue_outdoor-part1 | 17.31 / 11.16 | — | 88.26 ms | 0.05 GB |
| superglue_outdoor-part2 | 17.69 / 11.10 | — | 88.44 ms | 0.05 GB |
| **superglue_outdoor (2-stage)** | — | **5.62** (PyBSNN: 4.88) | **177.82 ms** (incl. 0.97 ms bridge) | **0.10 GB** |
| superglue_indoor-part1 | 17.42 / 11.19 | — | 88.80 ms | 0.05 GB |
| superglue_indoor-part2 | 17.21 / 11.13 | — | 88.52 ms | 0.05 GB |
| **superglue_indoor (2-stage)** | — | **5.61** (PyBSNN: 4.90) | **178.27 ms** (incl. 0.96 ms bridge) | **0.10 GB** |
