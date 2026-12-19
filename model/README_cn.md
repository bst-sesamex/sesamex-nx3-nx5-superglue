[English](./README.md) | 简体中文

# SuperGlue 模型文件说明

本版 [统一测速结果](../README_cn.md) 与 [分包计时方法](../evaluator/README_cn.md) 使用同一测试流程。以下运行示例和历史测量仅作单独参考。精度数据沿用此前的评测结果，本轮仅测试性能。原双段时延包含 CPU 桥接和部分内存同步。

全部 NX-5000-D016-M 与 NX-3000-D008-M 量化模型包均基于仓库 `conversion/assets/superglue/` 下归档的两段式静态 ONNX 模型，使用 BSTNNX 8.3.1（`weight_perchannel_kl`、`kl` 激活校准、`accuracy_level: 2`）编译生成。

- `c1200/superglue_outdoor-part1-c1200` / `a1000/superglue_outdoor-part1-a1000`：`superglue_outdoor-part1.ModelGraph.bin`、`.ModelGraph.bin.txt`、`.meta`、`.sdag.bin`、`weights.bin`
- `c1200/superglue_outdoor-part2-c1200` / `a1000/superglue_outdoor-part2-a1000`：`superglue_outdoor-part2.ModelGraph.bin`、`.ModelGraph.bin.txt`、`.meta`、`.sdag.bin`、`weights.bin`
- `c1200/superglue_indoor-part1-c1200` / `a1000/superglue_indoor-part1-a1000`：`superglue_indoor-part1.ModelGraph.bin`、`.ModelGraph.bin.txt`、`.meta`、`.sdag.bin`、`weights.bin`
- `c1200/superglue_indoor-part2-c1200` / `a1000/superglue_indoor-part2-a1000`：`superglue_indoor-part2.ModelGraph.bin`、`.ModelGraph.bin.txt`、`.meta`、`.sdag.bin`、`weights.bin`

## 推理性能（Aura C1200）

实测环境：NX-5000-D016-M（`libbsnnrt.so v0.13.0`、`fw master-v8.0.0`，默认自动引擎）。单段吞吐来自 `bsnn_sample_internal`（队列模式运行 5 次 / `-p 1 -l 10` 同步）；两段级联延时为 C++ 预热 3 轮后连续 15 轮 `part1 + bridge + part2` 中位数，不含前后处理。

| 模型 | 单段 FPS（队列 / 同步） | 两段级联 NPU FPS | 两段级联 NPU 耗时 | CMA 显存 |
| :--- | :--- | :--- | :--- | :--- |
| superglue_outdoor-part1 | 14.88 / 14.66 | — | 67.61 ms | 0.05 GB |
| superglue_outdoor-part2 | 14.85 / 14.66 | — | 67.55 ms | 0.05 GB |
| **superglue_outdoor（两段级联）** | — | **7.38** | **135.55 ms**（含 0.49 ms 段间桥接） | **0.10 GB** |
| superglue_indoor-part1 | 14.75 / 14.66 | — | 67.53 ms | 0.05 GB |
| superglue_indoor-part2 | 14.81 / 14.59 | — | 67.64 ms | 0.05 GB |
| **superglue_indoor（两段级联）** | — | **7.37** | **135.64 ms**（含 0.49 ms 段间桥接） | **0.10 GB** |

## 推理性能（Kalos A1000）

实测环境：NX-3000-D008-M（`libbsnnrt.so v0.13.0`、`fw master-v8.0.0`，默认自动引擎）。单段吞吐来自 `bsnn_sample_internal`（队列模式运行 5 次 / `-p 1 -l 5` 同步）；两段级联延时为 C++ 预热 3 轮后连续 5 轮 `part1 + bridge + part2` 中位数，不含前后处理。

| 模型 | 单段 FPS（队列 / 同步） | 两段级联 NPU FPS | 两段级联 NPU 耗时 | CMA 显存 |
| :--- | :--- | :--- | :--- | :--- |
| superglue_outdoor-part1 | 17.31 / 11.16 | — | 88.26 ms | 0.05 GB |
| superglue_outdoor-part2 | 17.69 / 11.10 | — | 88.44 ms | 0.05 GB |
| **superglue_outdoor（两段级联）** | — | **5.62**（PyBSNN: 4.88） | **177.82 ms**（含 0.97 ms 段间桥接） | **0.10 GB** |
| superglue_indoor-part1 | 17.42 / 11.19 | — | 88.80 ms | 0.05 GB |
| superglue_indoor-part2 | 17.21 / 11.13 | — | 88.52 ms | 0.05 GB |
| **superglue_indoor（两段级联）** | — | **5.61**（PyBSNN: 4.90） | **178.27 ms**（含 0.96 ms 段间桥接） | **0.10 GB** |
