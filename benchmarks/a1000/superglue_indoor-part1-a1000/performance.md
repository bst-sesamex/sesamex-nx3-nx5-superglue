# superglue · `superglue_indoor-part1-a1000`

NX-3 (A1000) · BSTNNX `8.3.1-de1720ad` · model `superglue_indoor`

## Test environment

| Item | Value |
|---|---|
| Board | Kalos · NX-3 (A1000) |
| System | BST OS `2.1.0_20261117-001338_371859`, kernel `5.10.59+2.0.0-rt52` |
| Runtime | libbsnnrt `0.13.0`, bstnpu `0.1.5`, firmware `master-v8.0.0`, auto engine |
| Tool | `tools/bench/bsnn_bench` (native C++17 build) |
| Method | Random input, batch 1. One untimed warm-up. Each of three rounds averages N synchronous `bsnn_run` + `bsnn_wait` calls. Report the median of the round means. Exclude input copies, explicit memory synchronization, CPU preprocessing and postprocessing. |
| Round length | A separate probe selects 50, 20, 8 or 3 calls per round at thresholds of 15, 80 and 300 ms. |
| Stability | Separate back-to-back run for at least 5 seconds after timing. |
| Date | 2026-12-18 |

## Results

| Item | Value |
|---|---|
| Timing status | Completed |
| Latency (median) | **87.061 ms** (rounds: 87.065, 87.055, 87.061 ms, 8 inferences per round) |
| Equivalent rate | **11.49 FPS** |
| Probe latency | 87.095 ms |
| NPU memory | 53.0 MiB (weights 6.4 MiB, internal 45.8 MiB, I/O 0.8 MiB) |
| Stability | 58 inferences in 5.06 s, 0 failures |
| `superglue_indoor` (each package once) | **173.889 ms / 5.75 FPS** |
| Model UID | `0x4d64dbe6` |

Equivalent FPS uses the unrounded package latency. A split-model estimate sums the displayed per-package latencies once each, excluding inter-stage work and repeated calls. Stability counts use a separate wall-clock interval. This timing test does not validate output accuracy.

## Inputs and outputs

| Tensor | Shape in metadata order | Type | Layout |
|---|---|---|---|
| in 0 | 2 × 512 × 1 × 1 | INT16 | DWH |
| in 1 | 2 × 512 × 1 × 1 | INT16 | DWH |
| in 2 | 1 × 512 × 1 × 1 | INT16 | DWH |
| in 3 | 1 × 512 × 1 × 1 | INT16 | DWH |
| in 4 | 256 × 512 × 1 × 1 | INT8 | DWH |
| in 5 | 256 × 512 × 1 × 1 | INT8 | DWH |
| in 6 | 512 × 1 × 1 × 1 | INT16 | WHD |
| in 7 | 512 × 1 × 1 × 1 | INT16 | WHD |
| out 0 | 256 × 512 × 2 × 1 | INT16 | DWH |

## Package

Directory `model/a1000/superglue_indoor-part1-a1000/`

| File | Size (bytes) | SHA256 |
|---|---:|---|
| `superglue_indoor-part1.ModelGraph.bin` | 1,296 | `dab6a1b60cebff05fb2186b25cd8a61f074082bee6fe3e52f5f287c597b52eaf` |
| `superglue_indoor-part1.ModelGraph.bin.txt` | 22,566 | `6e04dcc782239629df951a1dc157aa517538b9a469e21025b446544cb395c9a3` |
| `superglue_indoor-part1.meta` | 5,533 | `efc11e2626c73be1fcbafc82c279be0e1f5131c085114952bc1c0158c207a169` |
| `superglue_indoor-part1.sdag.bin` | 586,752 | `96d158e11e79387fdf307ad79a60440774336872c72a47ebd43067a79916cad7` |
| `weights.bin` | 6,741,504 | `9a9ba1a7f10ca40444a37c3ea907d45c50aee7d0c4669d319e6cc364d52e4d9a` |

## Reproduce

Run in the repository root on the target board.

```bash
sh tools/bench/build.sh
sh tools/benchmark.sh model/a1000/superglue_indoor-part1-a1000
```
