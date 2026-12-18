# superglue · `superglue_outdoor-part2-a1000`

NX-3 (A1000) · BSTNNX `8.3.1-de1720ad` · model `superglue_outdoor`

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
| Latency (median) | **86.834 ms** (rounds: 86.834, 86.828, 86.839 ms, 8 inferences per round) |
| Equivalent rate | **11.52 FPS** |
| Probe latency | 86.855 ms |
| NPU memory | 53.1 MiB (weights 6.4 MiB, internal 46.2 MiB, I/O 0.5 MiB) |
| Stability | 58 inferences in 5.04 s, 0 failures |
| `superglue_outdoor` (each package once) | **173.666 ms / 5.76 FPS** |
| Model UID | `0xecea957b` |

Equivalent FPS uses the unrounded package latency. A split-model estimate sums the displayed per-package latencies once each, excluding inter-stage work and repeated calls. Stability counts use a separate wall-clock interval. This timing test does not validate output accuracy.

## Inputs and outputs

| Tensor | Shape in metadata order | Type | Layout |
|---|---|---|---|
| in 0 | 256 × 512 × 2 × 1 | INT8 | DWH |
| in 1 | 512 × 1 × 1 × 1 | INT16 | WHD |
| in 2 | 512 × 1 × 1 × 1 | INT16 | WHD |
| out 0 | 512 × 512 × 1 × 1 | INT8 | WHD |

## Package

Directory `model/a1000/superglue_outdoor-part2-a1000/`

| File | Size (bytes) | SHA256 |
|---|---:|---|
| `superglue_outdoor-part2.ModelGraph.bin` | 1,176 | `1613983f4bbd6420647f76acca794dc144e9a1bb520a35a28a4e5c7b5a64c995` |
| `superglue_outdoor-part2.ModelGraph.bin.txt` | 20,751 | `95ae584e20854c72051af2cd27988dc53f36cc99e82164fe1fc6cdcc7dcaf0cd` |
| `superglue_outdoor-part2.meta` | 2,675 | `052a8ad7b59827b1b9f154352f4306b8fb51bc823fa9eca964d0f4e29e2955e2` |
| `superglue_outdoor-part2.sdag.bin` | 575,744 | `66d9e2eae20509b6301a41acd2db20b8dab7f4a56e9ca51c5f514af29c55b097` |
| `weights.bin` | 6,689,280 | `ab8365888f67c4b28e7f9eda461d3d05668531f846abf974ce2cba056c7f29b9` |

## Reproduce

Run in the repository root on the target board.

```bash
sh tools/bench/build.sh
sh tools/benchmark.sh model/a1000/superglue_outdoor-part2-a1000
```
