[English](./README.md) | 简体中文

# SuperGlue 模型转换说明

本文档说明 SuperGlue（`superglue_outdoor` 与 `superglue_indoor`）在 SesameX NX-5000-D016-M 与 NX-3000-D008-M 平台上的转换流程。模型转换包含三个步骤：导出静态两段式 ONNX → 准备校准数据 → 使用 `bstnnx_run` 执行量化编译。

## 发布模型列表
| 模型 | 输入张量 | 输出张量 | 运行时格式 |
| :--- | :--- | :--- | :--- |
| superglue_outdoor-part1 | `kpts0`, `kpts1`, `scores0`, `scores1`, `desc0`, `desc1`, `mask0`, `mask1` | `desc_out` (`1x256x2x512`, INT16) | `.bin` / `.meta` 模型包 |
| superglue_outdoor-part2 | `desc` (`1x256x2x512`), `mask0`, `mask1` | `scores` (`1x1x512x512`, INT16) | `.bin` / `.meta` 模型包 |
| superglue_indoor-part1 | `kpts0`, `kpts1`, `scores0`, `scores1`, `desc0`, `desc1`, `mask0`, `mask1` | `desc_out` (`1x256x2x512`, INT16) | `.bin` / `.meta` 模型包 |
| superglue_indoor-part2 | `desc` (`1x256x2x512`), `mask0`, `mask1` | `scores` (`1x1x512x512`, INT16) | `.bin` / `.meta` 模型包 |

## 三步转换流程

### 步骤 1：导出静态 ONNX
上游实现：[magicleap/SuperGluePretrainedNetwork](https://github.com/magicleap/SuperGluePretrainedNetwork)。

本仓库的代码许可见 [LICENSE](../LICENSE)。[SuperGlue](https://github.com/magicleap/SuperGluePretrainedNetwork/blob/master/LICENSE) 和 [SuperPoint](https://github.com/magicleap/SuperPointPretrainedNetwork/blob/master/LICENSE) 的上游公开许可限制使用范围和再分发，仅授权符合条件的非商业研究用途。商业使用或向第三方交付相关权重及衍生模型前，请确认已取得相应授权。

本目录的转换资产及 SHA-256 见 [文件清单](./ASSETS.md)。

仓库 `assets/superglue/` 已归档静态 shape、经 NPU 友好优化的 ONNX 图与原始 PyTorch 权重：
- `superglue_outdoor_kpts_512_part1.onnx` / `superglue_outdoor_kpts_512_part2.onnx`
- `superglue_indoor_kpts_512_part1.onnx` / `superglue_indoor_kpts_512_part2.onnx`
- `superglue_outdoor.pth`、`superglue_indoor.pth`、`superpoint_v1.pth`

导出阶段实施的数学等价 NPU 优化（FP32 余弦相似度 `1.000000`）：
1. **双图打包 2D 注意力**：将左右图沿 `H=2` 打包为 `[1, 256, 2, 512]`，融合全部 `Conv1d + BN1d` 为 `Conv2d(1x1)`，单算子并行计算 8 个注意力头（`2x4`）。
2. **零 `DspTranspose` 重写**：使用 `Split + Reshape + Concat` 替代多头注意力中的 `Transpose(0, 2, 1, 3)`，本次图改写移除了 72 个 `DspTranspose` 算子。
3. **残差流 SmoothQuant + CLE**：跨残差层平滑迁移激活通道离群值至权重侧，并将权重幅值约束在 `< 3.5`（低于 NX-5000-D016-M INT8 权重上限）。
4. **两段式切分（`0..9`、`9..18`）**：使每段子图严格位于 BSTNNX 8.3.1 的 256 DAG 硬件约束内（约 150 个任务/段），段间仅传递单个 INT16 `desc` 张量（`512 KB`）。

### 步骤 2：准备校准数据
1. 为 `part1` 准备 115 组代表性 HPatches `.npy` 校准样本（使用 SuperPoint 提取，上限 `K=512`，含归一化坐标及 20% 随机截断掩码偏置 `-32.0`），放入 `./calibration_npys/superglue/{kpts0,kpts1,scores0,scores1,desc0,desc1,mask0,mask1}/`。
2. 完成 `part1` 编译后，使用相同 115 组样本推理 `part1` 并按其 INT16 输出量化比例（`0.000244140625`）伪量化生成 `desc` 张量，放入 `./calibration_npys/superglue_part2_{outdoor,indoor}/desc/`，确保 `part2` 校准分布与板端 `part1` 输出严格一致。

### 步骤 3：使用 `bstnnx_run` 执行量化编译（BSTNNX 8.3.1）
在 BSTNNX 8.3.1 Docker 环境中执行量化编译（与 NX-5000-D016-M 及 NX-3000-D008-M 板端 `libbsnnrt.so v0.13.0` / 固件 `master-v8.0.0` 完全匹配）：
```shell
cd conversion
# NX-5000-D016-M（NX-3000-D008-M 将 configs/c1200/..._c1200.yaml 替换为 configs/a1000/..._a1000.yaml）
bstnnx_run --config configs/c1200/superglue_outdoor_part1_c1200.yaml
# 基于 part1 输出生成 ./calibration_npys/superglue_part2_outdoor/desc/
bstnnx_run --config configs/c1200/superglue_outdoor_part2_c1200.yaml

bstnnx_run --config configs/c1200/superglue_indoor_part1_c1200.yaml
# 基于 part1 输出生成 ./calibration_npys/superglue_part2_indoor/desc/
bstnnx_run --config configs/c1200/superglue_indoor_part2_c1200.yaml
```

## 输出协议
`part2` 输出 `1x1x512x512` 原始相似度得分矩阵 `scores`（INT16，`scale=0.00390625`）。后处理拼接学习得到的 dustbin 分数（`outdoor=4.41237974`，`indoor=2.34571481`），执行 20 步 Sinkhorn 最优传输并按互最近邻与置信度阈值（`0.2`）筛选输出最终匹配对。详见 `runtime/python/pybsnn_demo.py` 与 `runtime/cpp/src/sg_match.cpp`。

## 转换环境
`bstnnx_run` 编译工具链运行于 x86 Docker 容器（`bsnn_tools:8.3.1`），不随本仓库分发，请通过官方渠道获取对应工具链包。
