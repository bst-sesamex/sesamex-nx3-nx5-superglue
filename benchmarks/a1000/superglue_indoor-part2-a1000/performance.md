# superglue · `superglue_indoor-part2-a1000`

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
| Latency (median) | **86.828 ms** (rounds: 86.952, 86.828, 86.823 ms, 8 inferences per round) |
| Equivalent rate | **11.52 FPS** |
| Probe latency | 86.859 ms |
| NPU memory | 53.1 MiB (weights 6.4 MiB, internal 46.2 MiB, I/O 0.5 MiB) |
| Stability | 58 inferences in 5.04 s, 0 failures |
| `superglue_indoor` (each package once) | **173.889 ms / 5.75 FPS** |
| Model UID | `0x5a7e5a13` |

Equivalent FPS uses the unrounded package latency. A split-model estimate sums the displayed per-package latencies once each, excluding inter-stage work and repeated calls. Stability counts use a separate wall-clock interval. This timing test does not validate output accuracy.

## Inputs and outputs

| Tensor | Shape in metadata order | Type | Layout |
|---|---|---|---|
| in 0 | 256 × 512 × 2 × 1 | INT8 | DWH |
| in 1 | 512 × 1 × 1 × 1 | INT16 | WHD |
| in 2 | 512 × 1 × 1 × 1 | INT16 | WHD |
| out 0 | 512 × 512 × 1 × 1 | INT8 | WHD |

## Package

Directory `model/a1000/superglue_indoor-part2-a1000/`

| File | Size (bytes) | SHA256 |
|---|---:|---|
| `superglue_indoor-part2.ModelGraph.bin` | 1,236 | `586484949c894c688296381ad0edacfd3b5186457f1fa1bc5666b9a7979cd6ac` |
| `superglue_indoor-part2.ModelGraph.bin.txt` | 21,651 | `511860ec532f999cd27153b2ea464e674efc53fc3e8c0be2e6f245dad6382515` |
| `superglue_indoor-part2.meta` | 2,674 | `1432abe243aa669f04d9c97cdcd021f886c38329b7a7a126ec5072521e8afb84` |
| `superglue_indoor-part2.sdag.bin` | 578,816 | `c6b85f020aa42b1c6e327b88dcfb6babe6714c73baf8c8a7f29fc82c4138e28a` |
| `weights.bin` | 6,689,280 | `6a5080340ea8c5ff876e6987a8eb3b2d0e08f310ac1272bf3884bcea1bac7073` |

## Reproduce

Run in the repository root on the target board.

```bash
sh tools/bench/build.sh
sh tools/benchmark.sh model/a1000/superglue_indoor-part2-a1000
```
