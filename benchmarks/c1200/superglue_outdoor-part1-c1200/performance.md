# superglue · `superglue_outdoor-part1-c1200`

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
| Latency (median) | **67.269 ms** (rounds: 67.262, 67.269, 67.282 ms, 20 inferences per round) |
| Equivalent rate | **14.87 FPS** |
| Probe latency | 67.549 ms |
| NPU memory | 53.0 MiB (weights 6.4 MiB, internal 45.8 MiB, I/O 0.8 MiB) |
| Stability | 75 inferences in 5.05 s, 0 failures |
| `superglue_outdoor` (each package once) | **134.549 ms / 7.43 FPS** |
| Model UID | `0x47ecacab` |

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

Directory `model/c1200/superglue_outdoor-part1-c1200/`

| File | Size (bytes) | SHA256 |
|---|---:|---|
| `superglue_outdoor-part1.ModelGraph.bin` | 1,256 | `a370a1179c111e2e9714668f26fe9a573dc68aa25c92c2b0b29679fcd3bb0368` |
| `superglue_outdoor-part1.ModelGraph.bin.txt` | 21,965 | `8bce37709c75cb28ed436d6a87811b1297220c60a3700f5145e63d1b3ed99848` |
| `superglue_outdoor-part1.meta` | 5,532 | `48482d2b89040e80bcbe2f4cbc0a351286a2e8b47af1570b5c36920caca349c9` |
| `superglue_outdoor-part1.sdag.bin` | 578,560 | `0db771a7e24f7ab69eea5b2571c9bde7a4d149badb8b356ece7e484b8257a56e` |
| `weights.bin` | 6,741,504 | `f0f4ef4e966e1ac12f18a441d8ae9bdfde9c6196f17b2a69edfdd496ed986217` |

## Reproduce

Run in the repository root on the target board.

```bash
sh tools/bench/build.sh
sh tools/benchmark.sh model/c1200/superglue_outdoor-part1-c1200
```
