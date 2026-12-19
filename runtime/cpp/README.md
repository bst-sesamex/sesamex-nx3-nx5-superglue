English | [简体中文](./README_cn.md)

# SuperGlue Cross-Compilation and On-Device Deployment

Use the SDK container supplied for the target platform. Run platform examples separately, starting in a fresh shell at the repository root and loading only the target SDK environment.

## Optional feature export

The demo uses the supplied image pair and features in `test_data/`. You can skip export for these inputs. To export features on the host, install PyTorch, Kornia, OpenCV and NumPy. Prepare the project with `models/superpoint.py` and matching weights under the [upstream terms](../../README.md). Enter its absolute path.

```bash
read -r -p "SuperPoint project path: " SP_PROJECT
python3 runtime/cpp/tools/dump_features.py \
  --image0 runtime/cpp/assets/DSC_0411.JPG --image1 runtime/cpp/assets/DSC_0410.JPG \
  --train-dir "$SP_PROJECT" --out-dir exported_features
```

Use the four files in `exported_features/` as a set.

| File | Description |
| :--- | :--- |
| `feat0.bin` / `feat1.bin` | Features in `SGF1` binary format (up to 512 keypoints, scores, 256-D descriptors) |
| `image0_prepared.png` / `image1_prepared.png` | Prepared images matching feature coordinates; `--img0/--img1` on board must use these |

## SDK Cross-Compilation
Cross-compile inside the NX-5000-D016-M SDK Docker container (`C1200 SDK`) or NX-3000-D008-M SDK Docker container (`A1000 SDK`):
```bash
(cd runtime/cpp && source /opt/bstos/c1200-jammy-arm64-sdk/environment-setup-sdk && bash build.sh c1200)
(cd runtime/cpp && source /opt/bstos/a1000b-jammy-arm64-sdk/environment-setup-sdk && bash build.sh a1000)
```

`build.sh <c1200|a1000>` performs a clean Release CMake build producing `build/superglue-<target>` and copies it automatically to `../prebuild/superglue-<target>`.

| Artifact | Description |
| :--- | :--- |
| `../prebuild/superglue-c1200` | AArch64 ELF executable for NX-5000-D016-M boards |
| `../prebuild/superglue-a1000` | AArch64 ELF executable for NX-3000-D008-M boards |

> Always rebuild after switching `libbsnnrt.so` runtime versions; `usr/include/bsnn.h` must match the on-board runtime.

## On-Device Execution

Option 1 — Run directly from the repository layout (auto-locates `../prebuild/superglue-c1200`, `../../model/c1200/superglue_{outdoor,indoor}-part{1,2}-c1200/`, and `../../test_data/`):
```bash
cd runtime/cpp

# Run superglue_outdoor and save visualization (replace c1200 with a1000 on NX-3000-D008-M)
sh run_demo.sh c1200 outdoor --save 1
sh run_demo.sh a1000 outdoor --save 1

# Run superglue_indoor and save visualization to result-c1200/superglue_indoor_inferresult.jpg
sh run_demo.sh c1200 indoor --save 1

# Benchmark 15 loops after 3 warmup iterations
sh run_demo.sh c1200 outdoor --warmup 3 --loop 15 --save 0
```

Preserve the model, runtime and test-data directories when deploying to the board.

## Command-Line Arguments

| Option | Default | Description |
| :--- | :--- | :--- |
| `--model <path>` | `part1.meta` | Path to SuperGlue part1 `.meta` file |
| `--model2 <path>` | `part2.meta` | Path to SuperGlue part2 `.meta` file (optional for single-stage) |
| `--feat0/--feat1 <path>` | `../../test_data/feat*.bin` | `SGF1` feature binary files |
| `--img0/--img1 <path>` | `../../test_data/image*_prepared.png` | Prepared image files |
| `--bin-score <float>` | `4.41237974` (outdoor) / `2.34571481` (indoor) | Learned SuperGlue dustbin score |
| `--sinkhorn-iters <int>` | `20` | Log-domain Sinkhorn optimal transport iterations |
| `--threshold <float>` | `0.2` | Match confidence threshold |
| `--max-draw <int>` | `512` | Maximum number of matches drawn |
| `--warmup <int>` | `3` | Warmup iterations before timing |
| `--loop <int>` | `10` | Timed inference iterations |
| `--save [0\|1]` | `1` | Save match visualization image |
| `--output <path>` | `superglue_outdoor_inferresult.jpg` | Output filename (placed in `--result-dir` if bare) |
| `--result-dir <path>` | `result-c1200` | Output directory |
| `--core-mask` / `--die-sel` | `0` / `-1` | `bsnn_init` core mask / dual-die selector |
