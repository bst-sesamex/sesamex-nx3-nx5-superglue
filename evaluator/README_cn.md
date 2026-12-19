[English](./README.md) | 简体中文

# SuperGlue 模型评测说明

## NPU 推理基准

2026-12-18 · libbsnnrt 0.13.0 · 固件 master-v8.0.0 · 自动选核。

| 板卡 | 系统 | 内核 | bstnpu 驱动 |
|---|---|---|---|
| NX-3000-D008-M | 2.1.0_20261117-001338_371859 | 5.10.59+2.0.0-rt52 | 0.1.5 |
| NX-5000-D016-M | V2.1.1_20261210-224245_391612 | 6.1.64-rt17 | 0.2.3 |

每个模型包使用随机输入，batch 为 1。首次预热后，在板端用单调时钟仅测量 `bsnn_run` 和 `bsnn_wait`，不计输入复制、显式内存同步及 CPU 前后处理。每轮执行 N 次并计算平均时延，取 3 轮平均时延的中位数。折算 FPS 为 1000 除以时延（毫秒）。多段模型按每个包独立测得的时延各计一次后求和，未计入段间处理和重复调用。此值不能代表完整任务吞吐量。

先独立探测两次调用的平均时延。低于 15 ms、15 至不足 80 ms、80 至不足 300 ms、300 ms 及以上分别使用 50、20、8、3 次。单包折算速率由工具使用未舍入时延计算。多包使用各段报告中的毫秒值相加。稳定性测试另行连续运行至少 5 秒，按执行状态统计调用次数。数字链接指向逐包报告。本次测试不验证精度。

| 模型 | 包数 | NX-3000-D008-M (ms / FPS) | NX-5000-D016-M (ms / FPS) |
|---|---:|---:|---:|
| `superglue_indoor` | 2 | 173.889 / 5.75 ([1](../benchmarks/a1000/superglue_indoor-part1-a1000/performance.md) [2](../benchmarks/a1000/superglue_indoor-part2-a1000/performance.md)) | 134.735 / 7.42 ([1](../benchmarks/c1200/superglue_indoor-part1-c1200/performance.md) [2](../benchmarks/c1200/superglue_indoor-part2-c1200/performance.md)) |
| `superglue_outdoor` | 2 | 173.666 / 5.76 ([1](../benchmarks/a1000/superglue_outdoor-part1-a1000/performance.md) [2](../benchmarks/a1000/superglue_outdoor-part2-a1000/performance.md)) | 134.549 / 7.43 ([1](../benchmarks/c1200/superglue_outdoor-part1-c1200/performance.md) [2](../benchmarks/c1200/superglue_outdoor-part2-c1200/performance.md)) |

### 复测步骤

在目标板安装 g++（C++17）、libbsnnrt 和 libbsrpc 开发文件。从仓库根目录在 Bash 中执行，按板卡选择一个平台。

```bash
CHIP=c1200  # NX-5000-D016-M: c1200, NX-3000-D008-M: a1000
sh tools/bench/build.sh
for pkg in model/"$CHIP"/*/; do
    [ -f "$pkg/weights.bin" ] || continue
    printf "%s\n" "$pkg"
    sh tools/benchmark.sh "$pkg" || break
done
```

> 以下运行示例和历史测量仅作单独参考。精度数据沿用此前的评测结果，本轮仅测试性能。原双段时延包含 CPU 桥接和部分内存同步。

本文档记录 SuperGlue（`superglue_outdoor` 与 `superglue_indoor`）在 SesameX NX-5000-D016-M 与 NX-3000-D008-M 平台上的性能与精度评测口径及实测数据。

## 环境前提
- 开发板：NX-5000-D016-M 或 NX-3000-D008-M，已安装板端 `libbsnnrt.so`（`v0.13.0`，固件 `master-v8.0.0`）。
- Python 3 + `pybsnn`（板端需已安装 `pybsnn`）。
- 精度评测依赖：HPatches Sequences 数据集（`hpatches-sequences-release`）、SuperPoint（`superpoint_v1.pth`）、OpenCV（`cv2.findHomography`）及 ONNX Runtime / BSTNNX 评测环境。

## 数据集与评测协议
- 评测数据集：官方 HPatches Sequences（遵循 SuperGlue / LightGlue 协议剔除分辨率 >1200px 的高分辨率序列，共 `108` 个有效单应性场景 × 5 对 = `540` 组图对；短边缩放至 `480`，SuperPoint `K=512`、`detection_threshold=0.0`、`nms_radius=3`）。
- 严格按场景划分（`seed=0`，`calib_ratio=0.2`）：
  - **校准集**：`23` 个场景（`115` 组图对，含 20% 样本随机截断至 `[384, 512)` 关键点以覆盖掩码路径）。
  - **独立测试集**：`85` 个场景（`425` 组图对，与校准集完全无场景重叠）。
- 匹配与单应性估计协议：对数域 Sinkhorn 最优传输（`20` 步，`match_threshold=0.2`，学习得到的 dustbin 分数 `outdoor=4.41237974`、`indoor=2.34571481`），DLT 单应性与 OpenCV RANSAC 单应性（`ransacReprojThreshold=0.5 px`）。
- 图对验证数据：见 `../test_data/`（`feat0.bin`、`feat1.bin`、`image0_prepared.png`、`image1_prepared.png`）。

## 运行方式
从板端仓库根目录启动，示例使用已准备好的图像对及对应特征。默认使用 NX-5000-D016-M，NX-3000-D008-M 上请将 `CHIP` 设为 `a1000`。

```bash
CHIP=c1200
for variant in outdoor indoor; do
    (cd runtime/python && python3 pybsnn_demo.py "$variant")
    (cd runtime/cpp && sh run_demo.sh "$CHIP" "$variant" --warmup 3 --loop 15 --save 1)
done
```

## 性能评测（Aura C1200）
测试条件：NX-5000-D016-M（`libbsnnrt.so v0.13.0`、`fw master-v8.0.0`，默认自动引擎）。单段吞吐来自 `bsnn_sample_internal`（队列模式运行 5 次 / `-p 1 -l 10` 同步）；两段级联延时为 C++ 预热 3 轮后 15 轮 `part1 + bridge + part2` 单调时钟中位数，不含前后处理。

| 模型 | 输入尺寸 | 单段 FPS（队列 / 同步） | 两段级联 NPU FPS | 两段级联 NPU 耗时 | CPU 后处理（Sinkhorn 20 步） | 端到端耗时（FPS） | CMA 显存 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| superglue_outdoor-part1 | `2x512`、`1x512`、`256x512`、`512`（×2） | 14.88 / 14.66 | — | 67.61 ms | — | — | 0.05 GB |
| superglue_outdoor-part2 | `256x2x512`、`512`（×2） | 14.85 / 14.66 | — | 67.55 ms | — | — | 0.05 GB |
| **superglue_outdoor（两段级联）** | **512 kpts** | — | **7.38**（PyBSNN: 7.07） | **135.55 ms**（桥接 0.49 ms） | 82.64 ms | 218.69 ms（4.57 FPS） | **0.10 GB** |
| superglue_indoor-part1 | `2x512`、`1x512`、`256x512`、`512`（×2） | 14.75 / 14.66 | — | 67.53 ms | — | — | 0.05 GB |
| superglue_indoor-part2 | `256x2x512`、`512`（×2） | 14.81 / 14.59 | — | 67.64 ms | — | — | 0.05 GB |
| **superglue_indoor（两段级联）** | **512 kpts** | — | **7.37**（PyBSNN: 7.08） | **135.64 ms**（桥接 0.49 ms） | 83.31 ms | 219.44 ms（4.56 FPS） | **0.10 GB** |

## 性能评测（Kalos A1000）
测试条件：NX-3000-D008-M（`libbsnnrt.so v0.13.0`、`fw master-v8.0.0`，默认自动引擎）。单段吞吐来自 `bsnn_sample_internal`（队列模式运行 5 次 / `-p 1 -l 5` 同步）；两段级联延时为 C++ 预热 3 轮后 5 轮 `part1 + bridge + part2` 单调时钟中位数，不含前后处理。

| 模型 | 输入尺寸 | 单段 FPS（队列 / 同步） | 两段级联 NPU FPS | 两段级联 NPU 耗时 | CPU 后处理（Sinkhorn 20 步） | 端到端耗时（FPS） | CMA 显存 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| superglue_outdoor-part1 | `2x512`、`1x512`、`256x512`、`512`（×2） | 17.31 / 11.16 | — | 88.26 ms | — | — | 0.05 GB |
| superglue_outdoor-part2 | `256x2x512`、`512`（×2） | 17.69 / 11.10 | — | 88.44 ms | — | — | 0.05 GB |
| **superglue_outdoor（两段级联）** | **512 kpts** | — | **5.62**（PyBSNN: 4.88） | **177.82 ms**（桥接 0.97 ms） | 464.60 ms | 644.12 ms（1.55 FPS） | **0.10 GB** |
| superglue_indoor-part1 | `2x512`、`1x512`、`256x512`、`512`（×2） | 17.42 / 11.19 | — | 88.80 ms | — | — | 0.05 GB |
| superglue_indoor-part2 | `256x2x512`、`512`（×2） | 17.21 / 11.13 | — | 88.52 ms | — | — | 0.05 GB |
| **superglue_indoor（两段级联）** | **512 kpts** | — | **5.61**（PyBSNN: 4.90） | **178.27 ms**（桥接 0.96 ms） | 465.76 ms | 647.43 ms（1.54 FPS） | **0.10 GB** |

## 精度评测（HPatches 独立测试集，425 组图对）

### `superglue_outdoor`（浮点 ONNX vs. C1200 & A1000 PTQ）
| 指标 | Float ONNX (FP32) | NX-5000-D016-M PTQ（两段式，8.3.1） | NX-3000-D008-M PTQ（两段式，8.3.1） | 差异（NX-3000-D008-M vs FP32） |
| :--- | :--- | :--- | :--- | :--- |
| DLT AUC @1/3/5 px | 29.24 / 61.45 / 72.96% | 17.00 / 50.05 / 64.15% | 16.28 / 49.13 / 63.75% | -12.96 / -12.32 / -9.21% |
| RANSAC AUC @1/3/5 px | 33.66 / 56.09 / 67.91% | 31.78 / 53.86 / 65.87% | 31.74 / 53.32 / 66.05% | -1.92 / -2.77 / -1.86% |
| **`ransac_mAA`** | **52.55%** | **50.50%** | **50.37%** | **-2.18%** |
| Mean / Median matches | 276.7 / 284.0 | 264.5 / 271.0 | 268.8 / 275.0 | -7.9 / -9.0 |
| Median prec@1px / prec@3px | 36.19% / 93.88% | 33.56% / 84.50% | 33.21% / 84.78% | -2.98% / -9.10% |
| Median RANSAC inliers | 62.0 (22.71%) | 53.0 (21.14%) | 56.0 (21.13%) | -6.0 (-1.58%) |
| Stage 1300 硬件余弦相似度 | 1.0000 | `0.9951` (p1) / `0.9552` (p2) | `0.9951` (p1) / `0.9437` (p2) | — |

### `superglue_indoor`（浮点 ONNX vs. C1200 & A1000 PTQ）
| 指标 | Float ONNX (FP32) | NX-5000-D016-M PTQ（两段式，8.3.1） | NX-3000-D008-M PTQ（两段式，8.3.1） | 差异（NX-3000-D008-M vs FP32） |
| :--- | :--- | :--- | :--- | :--- |
| DLT AUC @1/3/5 px | 10.49 / 35.66 / 48.98% | 6.99 / 32.85 / 47.37% | 8.32 / 33.44 / 47.56% | -2.17 / -2.22 / -1.42% |
| RANSAC AUC @1/3/5 px | 32.38 / 54.48 / 65.40% | 32.25 / 53.01 / 64.35% | 31.68 / 53.19 / 64.95% | -0.70 / -1.29 / -0.45% |
| **`ransac_mAA`** | **50.75%** | **49.87%** | **49.94%** | **-0.81%** |
| Mean / Median matches | 316.9 / 329.0 | 317.9 / 331.0 | 313.5 / 325.0 | -3.4 / -4.0 |
| Median prec@1px / prec@3px | 29.28% / 77.36% | 28.49% / 74.79% | 29.01% / 75.49% | -0.27% / -1.87% |
| Median RANSAC inliers | 59.0 (18.70%) | 58.0 (18.01%) | 58.0 (18.29%) | -1.0 (-0.41%) |
| Stage 1300 硬件余弦相似度 | 1.0000 | `0.9956` (p1) / `0.9976` (p2) | `0.9957` (p1) / `0.9974` (p2) | — |

## 验证结论
- 随仓演示图对上，C++ 与 Python（`pybsnn_demo.py`）输出匹配数完全一致：NX-5000-D016-M（`outdoor` 均为 `248` 对，`indoor` 均为 `288` 对），NX-3000-D008-M（`outdoor` 均为 `241` 对，`indoor` 均为 `282` 对）。
