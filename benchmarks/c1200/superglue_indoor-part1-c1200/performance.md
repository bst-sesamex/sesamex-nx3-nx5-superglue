# superglue · `superglue_indoor-part1-c1200`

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
| Latency (median) | **67.421 ms** (rounds: 67.463, 67.421, 67.419 ms, 20 inferences per round) |
| Equivalent rate | **14.83 FPS** |
| Probe latency | 67.495 ms |
| NPU memory | 53.0 MiB (weights 6.4 MiB, internal 45.8 MiB, I/O 0.8 MiB) |
| Stability | 75 inferences in 5.07 s, 0 failures |
| `superglue_indoor` (each package once) | **134.735 ms / 7.42 FPS** |
| Model UID | `0xc66c8e66` |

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

Directory `model/c1200/superglue_indoor-part1-c1200/`

| File | Size (bytes) | SHA256 |
|---|---:|---|
| `superglue_indoor-part1.ModelGraph.bin` | 1,296 | `dab6a1b60cebff05fb2186b25cd8a61f074082bee6fe3e52f5f287c597b52eaf` |
| `superglue_indoor-part1.ModelGraph.bin.txt` | 22,566 | `6e04dcc782239629df951a1dc157aa517538b9a469e21025b446544cb395c9a3` |
| `superglue_indoor-part1.meta` | 5,531 | `ec9a2a9ff1e22f657973be8c5d542c1e4726c72c4f06cdefbda37409f7654a7d` |
| `superglue_indoor-part1.sdag.bin` | 580,608 | `ba1dbe67801ee04280a998642f8affa24910f8c4a79fe54365d3d218897b2e50` |
| `weights.bin` | 6,741,504 | `9310ce9382f3511ad6c02cb1b216093b190894b761a9090a7a19962fc1dc01f2` |

## Reproduce

Run in the repository root on the target board.

```bash
sh tools/bench/build.sh
sh tools/benchmark.sh model/c1200/superglue_indoor-part1-c1200
```
