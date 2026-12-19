[English](./README.md) | 简体中文

# SuperGlue 交叉编译与板端部署说明

主机编译请使用目标平台配套的 SDK 容器。以下各平台示例独立执行。在新终端中从仓库根目录开始，按目标平台加载一个 SDK 环境。

## 可选的特征导出

仓库已在 `test_data/` 提供配对的特征和图像。运行随附示例无需重新导出。如需重新提取，请在主机安装 PyTorch、Kornia、OpenCV 和 NumPy，按[上游许可](../../README_cn.md)准备含 `models/superpoint.py` 与配套权重的工程。输入该工程的绝对路径。

```bash
read -r -p "SuperPoint project path: " SP_PROJECT
python3 runtime/cpp/tools/dump_features.py \
  --image0 runtime/cpp/assets/DSC_0411.JPG --image1 runtime/cpp/assets/DSC_0410.JPG \
  --train-dir "$SP_PROJECT" --out-dir exported_features
```

导出到 `exported_features/` 的四个文件应配套使用。

| 文件 | 说明 |
| :--- | :--- |
| `feat0.bin` / `feat1.bin` | `SGF1` 二进制格式特征（最多 512 关键点、置信度分数与 256 维描述子） |
| `image0_prepared.png` / `image1_prepared.png` | 与关键点坐标对齐的预处理图；板端 `--img0/--img1` 必须使用该图 |

## SDK 交叉编译
在 NX-5000-D016-M SDK Docker 容器（`C1200 SDK`）或 NX-3000-D008-M SDK Docker 容器（`A1000 SDK`）中执行交叉编译：
```bash
(cd runtime/cpp && source /opt/bstos/c1200-jammy-arm64-sdk/environment-setup-sdk && bash build.sh c1200)
(cd runtime/cpp && source /opt/bstos/a1000b-jammy-arm64-sdk/environment-setup-sdk && bash build.sh a1000)
```

`build.sh <c1200|a1000>` 将自动完成 Release 模式 CMake 配置与编译，生成 `build/superglue-<target>` 并同步拷贝至 `../prebuild/superglue-<target>`。

| 编译产物 | 说明 |
| :--- | :--- |
| `../prebuild/superglue-c1200` | NX-5000-D016-M 板端 AArch64 可执行文件 |
| `../prebuild/superglue-a1000` | NX-3000-D008-M 板端 AArch64 可执行文件 |

> 切换板端 `libbsnnrt.so` 运行时版本后请重新编译，确保 `usr/include/bsnn.h` 与板端运行时一致。

## 板端运行

方式一：按仓库目录结构直接运行（自动定位 `../prebuild/superglue-c1200`、`../../model/c1200/superglue_{outdoor,indoor}-part{1,2}-c1200/` 与 `../../test_data/`）：
```bash
cd runtime/cpp

# 运行 superglue_outdoor 并保存可视化结果（NX-3000-D008-M 将 c1200 替换为 a1000）
sh run_demo.sh c1200 outdoor --save 1
sh run_demo.sh a1000 outdoor --save 1

# 运行 superglue_indoor 并保存可视化结果至 result-c1200/superglue_indoor_inferresult.jpg
sh run_demo.sh c1200 indoor --save 1

# 预热 3 轮后连续测速 15 轮
sh run_demo.sh c1200 outdoor --warmup 3 --loop 15 --save 0
```

部署时保留仓库中的模型、运行时和示例数据目录结构。

## 命令行参数

| 参数 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `--model <path>` | `part1.meta` | SuperGlue part1 `.meta` 路径 |
| `--model2 <path>` | `part2.meta` | SuperGlue part2 `.meta` 路径（单段模型可省略） |
| `--feat0/--feat1 <path>` | `../../test_data/feat*.bin` | `SGF1` 特征文件路径 |
| `--img0/--img1 <path>` | `../../test_data/image*_prepared.png` | 预处理图像路径 |
| `--bin-score <float>` | `4.41237974`（outdoor）/ `2.34571481`（indoor） | SuperGlue 学习得到的 dustbin 分数 |
| `--sinkhorn-iters <int>` | `20` | 对数域 Sinkhorn 最优传输迭代次数 |
| `--threshold <float>` | `0.2` | 匹配置信度阈值 |
| `--max-draw <int>` | `512` | 最大绘制匹配线数 |
| `--warmup <int>` | `3` | 计时前预热轮数 |
| `--loop <int>` | `10` | 计时推理轮数 |
| `--save [0\|1]` | `1` | 是否保存可视化结果图 |
| `--output <path>` | `superglue_outdoor_inferresult.jpg` | 输出图片文件名（纯文件名保存至 `--result-dir`） |
| `--result-dir <path>` | `result-c1200` | 输出目录 |
| `--core-mask` / `--die-sel` | `0` / `-1` | `bsnn_init` 核心掩码 / 双 die 选择 |
