[English](./README.md) | 简体中文

# SuperGlue 模型说明

适用平台为 **NX-3000-D008-M** 和 **NX-5000-D016-M**。

本目录给出 SuperGlue 示例的完整部署说明，包含模型转换、量化模型包、板端推理（Python / C++）与精度性能评测说明。

## 算法概述
- 任务: 图像特征匹配
- 论文: SuperGlue: Learning Feature Matching with Graph Neural Networks (CVPR 2020)
- 官方实现: Magic Leap SuperGluePretrainedNetwork—— https://github.com/magicleap/SuperGluePretrainedNetwork

本仓库的代码许可见 [LICENSE](./LICENSE)。[SuperGlue](https://github.com/magicleap/SuperGluePretrainedNetwork/blob/master/LICENSE) 和 [SuperPoint](https://github.com/magicleap/SuperPointPretrainedNetwork/blob/master/LICENSE) 的上游公开许可限制使用范围和再分发，仅授权符合条件的非商业研究用途。商业使用或向第三方交付相关权重及衍生模型前，请确认已取得相应授权。
- NX-5000-D016-M 部署架构: 18 层注意力图神经网络（9 组交替自注意力/交叉注意力）按层无损切分为两段 NPU 子图（`part1`: 0–8 层，`part2`: 9–17 层与最终投影），结合残差流 SmoothQuant+CLE 与零 `DspTranspose` 算子重写；板端 CPU 执行 20 步 Sinkhorn 最优传输与互最近邻阈值筛选。

## NPU 推理基准

每个模型包使用随机输入，batch 为 1。首次预热后，在板端用单调时钟仅测量 `bsnn_run` 和 `bsnn_wait`，不计输入复制、显式内存同步及 CPU 前后处理。每轮执行 N 次并计算平均时延，取 3 轮平均时延的中位数。折算 FPS 为 1000 除以时延（毫秒）。多段模型按每个包独立测得的时延各计一次后求和，未计入段间处理和重复调用。此值不能代表完整任务吞吐量。

| 模型 | 包数 | NX-3000-D008-M (ms / FPS) | NX-5000-D016-M (ms / FPS) |
|---|---:|---:|---:|
| `superglue_indoor` | 2 | 173.889 / 5.75 ([1](benchmarks/a1000/superglue_indoor-part1-a1000/performance.md) [2](benchmarks/a1000/superglue_indoor-part2-a1000/performance.md)) | 134.735 / 7.42 ([1](benchmarks/c1200/superglue_indoor-part1-c1200/performance.md) [2](benchmarks/c1200/superglue_indoor-part2-c1200/performance.md)) |
| `superglue_outdoor` | 2 | 173.666 / 5.76 ([1](benchmarks/a1000/superglue_outdoor-part1-a1000/performance.md) [2](benchmarks/a1000/superglue_outdoor-part2-a1000/performance.md)) | 134.549 / 7.43 ([1](benchmarks/c1200/superglue_outdoor-part1-c1200/performance.md) [2](benchmarks/c1200/superglue_outdoor-part2-c1200/performance.md)) |

数字链接为逐包报告。详见 [测试环境和复测命令](./evaluator/README_cn.md)。

以下运行示例和历史测量仅作单独参考。精度数据沿用此前的评测结果，本轮仅测试性能。原双段时延包含 CPU 桥接和部分内存同步。

## 支持的模型
| 模型 | 输入尺寸 | 任务 |
| :--- | :--- | :--- |
| superglue_outdoor (part1 + part2) | kpts0/kpts1 `2x512`<br>scores0/scores1 `1x512`<br>desc0/desc1 `256x512`<br>mask0/mask1 `512` | 图像特征匹配 |
| superglue_indoor (part1 + part2) | kpts0/kpts1 `2x512`<br>scores0/scores1 `1x512`<br>desc0/desc1 `256x512`<br>mask0/mask1 `512` | 图像特征匹配 |

## 目录结构
```text
.
├── conversion/                   # 模型转换配置、静态 ONNX 资产与转换说明
├── evaluator/                    # 精度 / 性能评测说明（HPatches 与板端实测）
├── model/                        # NX-5000-D016-M（c1200/）与 NX-3000-D008-M（a1000/）量化模型包（part1 + part2）
├── runtime/cpp/                  # C++ 推理（源码、CMakeLists.txt、build.sh [c1200|a1000]、run_demo.sh）
├── runtime/prebuild/             # 预编译 AArch64 可执行文件（superglue-c1200、superglue-a1000）
├── runtime/python/               # PyBSNN Python 推理（pybsnn_demo.py）
└── test_data/                    # 测试图、SGF1 特征文件与板端输出结果图
```

## 快速开始

将完整仓库复制到目标板并保留目录结构和执行权限。NX-3000-D008-M 使用 `a1000`，NX-5000-D016-M 使用 `c1200`。板端需安装 libbsnnrt 0.13.0。Python 示例还需要与系统镜像匹配的 PyBSNN、NumPy 和 OpenCV。以下命令在板端仓库根目录分别执行，任选所需示例。

### Python

```bash
(cd runtime/python && python3 pybsnn_demo.py outdoor)
(cd runtime/python && python3 pybsnn_demo.py indoor)
```

### C++

使用随附的预编译程序即可跳过编译。启动脚本根据板卡选择模型。

```bash
(cd runtime/cpp && bash run_demo.sh outdoor --save 1)
```

### 可选的主机交叉编译

在目标板配套的 SDK 容器内，从仓库根目录选择对应平台的一条命令。

```bash
# NX-5000-D016-M
(cd runtime/cpp && source /opt/bstos/c1200-jammy-arm64-sdk/environment-setup-sdk && bash build.sh c1200)
# NX-3000-D008-M
(cd runtime/cpp && source /opt/bstos/a1000b-jammy-arm64-sdk/environment-setup-sdk && bash build.sh a1000)
```

将生成的 `runtime/prebuild/` 中对应平台的程序随仓库部署到板端，保留 `model/`、`test_data/` 和运行时依赖，再执行上面的 C++ 示例。

测试图与结果对照见 `test_data/`。

## 结果图路径
- `test_data/superglue_outdoor_inferresult.jpg`: `superglue_outdoor` 在板端 C++ 链路的输出（248 组匹配点对）。
- `test_data/superglue_indoor_inferresult.jpg`: `superglue_indoor` 在板端 C++ 链路的输出（288 组匹配点对）。

## 评测说明
完整 HPatches 精度（浮点 vs. NX-5000-D016-M / NX-3000-D008-M PTQ）及 NX-5000-D016-M / NX-3000-D008-M 性能口径见 `evaluator/README_cn.md`。
