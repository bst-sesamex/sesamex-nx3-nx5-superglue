# superglue · `superglue_outdoor-part1-a1000`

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
| Latency (median) | **86.832 ms** (rounds: 86.829, 86.832, 86.901 ms, 8 inferences per round) |
| Equivalent rate | **11.52 FPS** |
| Probe latency | 86.913 ms |
| NPU memory | 53.0 MiB (weights 6.4 MiB, internal 45.8 MiB, I/O 0.8 MiB) |
| Stability | 58 inferences in 5.04 s, 0 failures |
| `superglue_outdoor` (each package once) | **173.666 ms / 5.76 FPS** |
| Model UID | `0x29258550` |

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

Directory `model/a1000/superglue_outdoor-part1-a1000/`

| File | Size (bytes) | SHA256 |
|---|---:|---|
| `superglue_outdoor-part1.ModelGraph.bin` | 1,256 | `a370a1179c111e2e9714668f26fe9a573dc68aa25c92c2b0b29679fcd3bb0368` |
| `superglue_outdoor-part1.ModelGraph.bin.txt` | 21,965 | `8bce37709c75cb28ed436d6a87811b1297220c60a3700f5145e63d1b3ed99848` |
| `superglue_outdoor-part1.meta` | 5,533 | `611d62330d86615a92a018209151ecc2e3ccc95632649a832e89504aa4a3ed83` |
| `superglue_outdoor-part1.sdag.bin` | 584,704 | `1830f3ea8475653a0ab96b91227314feb827f4de39cbe77296daaccfdee26653` |
| `weights.bin` | 6,741,504 | `ac56f65af668cb0352b2291a335d300e8546dc02eb8c79b7b848748a78c406c4` |

## Reproduce

Run in the repository root on the target board.

```bash
sh tools/bench/build.sh
sh tools/benchmark.sh model/a1000/superglue_outdoor-part1-a1000
```
