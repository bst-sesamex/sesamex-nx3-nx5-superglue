# superglue · `superglue_outdoor-part2-c1200`

NX-5 (C1200) · BSTNNX `8.3.1-de1720ad` · model `superglue_outdoor`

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
| Latency (median) | **67.280 ms** (rounds: 67.280, 67.287, 67.255 ms, 20 inferences per round) |
| Equivalent rate | **14.86 FPS** |
| Probe latency | 67.498 ms |
| NPU memory | 51.9 MiB (weights 6.4 MiB, internal 44.8 MiB, I/O 0.8 MiB) |
| Stability | 75 inferences in 5.05 s, 0 failures |
| `superglue_outdoor` (each package once) | **134.549 ms / 7.43 FPS** |
| Model UID | `0xf3957521` |

Equivalent FPS uses the unrounded package latency. A split-model estimate sums the displayed per-package latencies once each, excluding inter-stage work and repeated calls. Stability counts use a separate wall-clock interval. This timing test does not validate output accuracy.

## Inputs and outputs

| Tensor | Shape in metadata order | Type | Layout |
|---|---|---|---|
| in 0 | 256 × 512 × 2 × 1 | INT8 | DWH |
| in 1 | 512 × 1 × 1 × 1 | INT16 | WHD |
| in 2 | 512 × 1 × 1 × 1 | INT16 | WHD |
| out 0 | 512 × 512 × 1 × 1 | INT16 | WHD |

## Package

Directory `model/c1200/superglue_outdoor-part2-c1200/`

| File | Size (bytes) | SHA256 |
|---|---:|---|
| `superglue_outdoor-part2.ModelGraph.bin` | 1,176 | `1613983f4bbd6420647f76acca794dc144e9a1bb520a35a28a4e5c7b5a64c995` |
| `superglue_outdoor-part2.ModelGraph.bin.txt` | 20,751 | `95ae584e20854c72051af2cd27988dc53f36cc99e82164fe1fc6cdcc7dcaf0cd` |
| `superglue_outdoor-part2.meta` | 2,681 | `b6e99d377f33cdf47518d69cbf9bf30907c88606958bb7041cc5a12e8347c9a2` |
| `superglue_outdoor-part2.sdag.bin` | 573,440 | `eb33b065333eac27f1c34e2b7bcc3fdfdc2dc21afcf0d5f3352d397d3e0c973e` |
| `weights.bin` | 6,689,280 | `556c4993d742965c69c4a5cc47e11f10023afafdfa1a82f8fb4b043391d7a047` |

## Reproduce

Run in the repository root on the target board.

```bash
sh tools/bench/build.sh
sh tools/benchmark.sh model/c1200/superglue_outdoor-part2-c1200
```
