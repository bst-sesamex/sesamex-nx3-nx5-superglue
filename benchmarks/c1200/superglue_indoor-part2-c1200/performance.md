# superglue · `superglue_indoor-part2-c1200`

NX-5 (C1200) · BSTNNX `8.3.1-de1720ad` · model `superglue_indoor`

## Test environment

| Item | Value |
|---|---|
| Board | Aura · NX-5 (C1200) |
| System | BST OS `V2.1.1_20261210-224245_391612`, kernel `6.1.64-rt17` |
| Runtime | libbsnnrt `0.13.0`, bstnpu `0.2.3`, firmware `master-v8.0.0`, auto engine |
| Tool | `tools/bench/bsnn_bench` (native C++17 build) |
| Method | Random input, batch 1. One untimed warm-up. Each of three rounds averages N synchronous `bsnn_run` + `bsnn_wait` calls. Report the median of the round means. Exclude input copies, explicit memory synchronization, CPU preprocessing and postprocessing. |
| Round length | A separate probe selects 50, 20, 8 or 3 calls per round at thresholds of 15, 80 and 300 ms. |
| Stability | Separate back-to-back run for at least 5 seconds after timing. |
| Date | 2026-12-18 |

## Results

| Item | Value |
|---|---|
| Timing status | Completed |
| Latency (median) | **67.314 ms** (rounds: 67.337, 67.314, 67.313 ms, 20 inferences per round) |
| Equivalent rate | **14.86 FPS** |
| Probe latency | 67.302 ms |
| NPU memory | 51.9 MiB (weights 6.4 MiB, internal 44.8 MiB, I/O 0.8 MiB) |
| Stability | 75 inferences in 5.05 s, 0 failures |
| `superglue_indoor` (each package once) | **134.735 ms / 7.42 FPS** |
| Model UID | `0x65f5a936` |

Equivalent FPS uses the unrounded package latency. A split-model estimate sums the displayed per-package latencies once each, excluding inter-stage work and repeated calls. Stability counts use a separate wall-clock interval. This timing test does not validate output accuracy.

## Inputs and outputs

| Tensor | Shape in metadata order | Type | Layout |
|---|---|---|---|
| in 0 | 256 × 512 × 2 × 1 | INT8 | DWH |
| in 1 | 512 × 1 × 1 × 1 | INT16 | WHD |
| in 2 | 512 × 1 × 1 × 1 | INT16 | WHD |
| out 0 | 512 × 512 × 1 × 1 | INT16 | WHD |

## Package

Directory `model/c1200/superglue_indoor-part2-c1200/`

| File | Size (bytes) | SHA256 |
|---|---:|---|
| `superglue_indoor-part2.ModelGraph.bin` | 1,236 | `586484949c894c688296381ad0edacfd3b5186457f1fa1bc5666b9a7979cd6ac` |
| `superglue_indoor-part2.ModelGraph.bin.txt` | 21,651 | `511860ec532f999cd27153b2ea464e674efc53fc3e8c0be2e6f245dad6382515` |
| `superglue_indoor-part2.meta` | 2,680 | `b2efd202c6fc936914a14f8494cdc6bf1e48e48a22532be843fa1a91f62b8037` |
| `superglue_indoor-part2.sdag.bin` | 576,512 | `4f01cf98962808616f241324fdc232de56ae55e63e3a6859e11742b81de9624e` |
| `weights.bin` | 6,689,280 | `8857d7776ddaa0f17ab48e5ced78f2bc4c01d49d3ee192eeee8feac354035c3a` |

## Reproduce

Run in the repository root on the target board.

```bash
sh tools/bench/build.sh
sh tools/benchmark.sh model/c1200/superglue_indoor-part2-c1200
```
