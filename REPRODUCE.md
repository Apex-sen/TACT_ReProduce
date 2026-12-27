# TACT 复现说明

代码以作者发布的 PyTorch 实现为基线。统一入口 `reproduce.py` 支持源模型训练、Source Only 评估和 TACT 在线适配，覆盖眼底视盘/视杯、前列腺 MRI 和息肉分割。眼底任务另支持 SegFormer-B0。上游版本见 [M4cheal/TACT](https://github.com/M4cheal/TACT/tree/90d15bc8b86fe907b7a3e7f0d00c469f00d223ea)。

## TACT-Official 与自训权重

`tact` 是本项目唯一的 TACT 方法名。它使用上面固定提交的适应算法。命令行和结果表沿用 `tact`，无需增加版本开关。使用自训源模型时，请在项目根目录执行以下命令。第一条预检，第二条训练眼底 A 域并依次评估 Source Only 和 TACT。

```powershell
python run_benchmarks.py OPTIC --sources A --methods source-only tact --weights trained --device cuda:0 --seed 0 --name tact_official --check
python run_benchmarks.py OPTIC --sources A --methods source-only tact --weights trained --device cuda:0 --seed 0 --name tact_official
```

省略 `--sources A` 可依次训练和测试该基准的全部源域。省略 `--methods source-only tact` 会运行当前骨干支持的所有方法。可在原命令中追加 `--mode test` 复用已校验的自训模型。默认使用 ImageNet 骨干初始化，不会自动回退到作者发布的分割权重。

- 测试保留原始像素入队、熵归一化、FFT、结构掩蔽、损失、稀疏优化与两阶段更新时机。熵图为常量时，作者的归一化可能出现零分母。请优先使用各任务默认尺寸，部分自定义尺寸（如 256）会导致原始 FFT 窗口与记忆库维度不匹配。
- 本地工程负责设备选择、完整权重加载、目标流编排、掩膜导出与指标汇总。OPTIC 与 Prostate 的源训练继续使用图像和标注同步增强。报告结果时请注明使用自训源模型。
- 包含 TACT 测试的 `experiment.json` 和对应的 `complete.json` 设置中有 `tact_revision`。旧版无标记的 TACT 测试在其他设置完全相同时会重测，旧尝试的原始输出保留。权重和其余方法仍按原有校验规则复用。
- 运行 `python -m unittest discover -s tests -p test_tact_official.py -v` 可离线检查四个入口的核心段落、损失和依赖模块。参考摘要来自固定提交的源码，允许初始化对比损失时显式指定设备。

## 环境

在此目录下执行以下命令。论文使用 PyTorch 2.2.2 和 CUDA 11.8。[PyTorch 版本安装说明](https://pytorch.org/get-started/previous-versions/#v222)

```powershell
conda create -n tact-repro python=3.9.7
conda activate tact-repro
python -m pip install torch==2.2.2 torchvision==0.17.2 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements-runtime.txt
```

如果使用 CPU，将 PyTorch 安装命令中的 `cu118` 换成 `cpu`，并在运行命令中指定 `--device cpu`。项目依赖使用精简清单，其中 OpenCV 使用 headless 包，MedPy 使用 0.5.2。

## 数据和源模型

- 眼底和息肉使用 VPTTA 提供的预处理数据。[数据目录](https://drive.google.com/drive/folders/1axgu3-65un-wA_1OH-tQIUIEHEDrnS_-)
- 前列腺使用作者提供的切片和 CSV。[ProstateSlice.zip](https://drive.google.com/file/d/1b1qsZ5ZkkbSDD8VBYV8As8RsMYVeQQv-/view)
- 仅在复测发布权重时下载对应任务和主干网络的源模型。每个域的权重放在 `--models` 指定目录下的 `<源域>/last-Res_Unet.pth`，SegFormer 也使用这个文件名。[作者发布的模型目录](https://drive.google.com/drive/folders/1d-Z9ts73Cc7mEuMRMnwmDZrBdt7sFTja)

`--data` 指向直接包含 CSV 的目录。CSV 包含 `image,mask` 两列，行顺序决定域内样本顺序。保留解压后的目录结构。每个域使用 `<域>_train.csv` 和 `<域>_test.csv`，`REFUGE_Valid` 使用单个 `REFUGE_Valid.csv`。运行入口会检查所选域的 CSV 和权重文件。

## 运行实验

### 一键训练与测试（run_benchmarks.py）

用自己训练的分割模型时，运行 `run_benchmarks.py`。默认 `--mode all --weights trained`。每次只训练一个源域，训练结束后，各方法分别启动独立进程，加载该源域同一份 `last-Res_Unet.pth`，依次评估其余目标域，再切换至下一个源域。测试阶段不会从其他方法继承已适配的模型。

**训练准备**

- 项目根目录的 `training_state.py` 由训练、测试和调度脚本共用。上传服务器时请同步该文件、三个入口、各任务目录和 `reproduction_metrics.py`。
- ResUNet-34 默认使用 `models/pretrained/resnet34-333f7ec4.pth` 初始化编码器。可从 [PyTorch 下载](https://download.pytorch.org/models/resnet34-333f7ec4.pth)。官方旧格式文件的 SHA-256 为 `333f7ec4c6338da2cbed37f1fc0445f9624f1355633fa1d7eab79a91084c6cef`。OPTIC 的 SegFormer-B0 需要同目录的 `segformer_b0_backbone_weights.pth`。可以用 `--pretrained-root` 改目录。
- 自训流程无需下载作者训练好的各源域分割模型。沿用原项目的划分，每次训练合并当前源域的 train 和 test CSV，REFUGE_Valid 使用单个 CSV。其余域只参与这一轮的目标流评估。最低训练损失权重另存为 `pretrain-Res_Unet.pth`，不依据目标域指标选模型。
- OPTIC 和 Prostate 训练中的几何增强同步处理图像与掩膜，掩膜用最近邻插值。polyp 保留原无几何增强的训练流程。旧协议的权重与结果不会自动合并。第一次使用本版请换用新实验名。

**运行示例**

在项目根目录执行。以下两行先预检 OPTIC 的 A 域，再完成 A 域训练和七种方法评估。只需运行第二行也会自动预检。

```powershell
python run_benchmarks.py OPTIC --sources A --device cuda:0 --seed 42 --name tact_v2 --check
python run_benchmarks.py OPTIC --sources A --device cuda:0 --seed 42 --name tact_v2
```

以下命令分别演示完整轮换、仅训练、仅测试和限定方法，可按需单独选择。已完成的兼容任务会复用。

```powershell
python run_benchmarks.py all --device cuda:0 --seed 42 --name tact_v2
python run_benchmarks.py Prostate --mode train --device cuda:0 --seed 42 --name tact_v2
python run_benchmarks.py Prostate --mode test --device cuda:0 --seed 42 --name tact_v2
python run_benchmarks.py polyp --sources A B --methods source-only tact --device cuda:0 --seed 42 --name tact_v2
python run_benchmarks.py OPTIC --backbone segformer-b0 --rounds 3 --device cuda:0 --seed 42 --name segformer_v2
```

| 基准与主干 | 源域数 | 训练轮数 | 图像边长 | 默认方法数 |
| --- | ---: | ---: | ---: | ---: |
| OPTIC / ResUNet-34 | 5 | 200 | 512 | 7 |
| Prostate / ResUNet-34 | 6 | 100 | 384 | 7 |
| polyp / ResUNet-34 | 4 | 200 | 352 | 7 |
| OPTIC / SegFormer-B0 | 5 | 100 | 512 | 2 |

`--seed` 默认 0，传递给训练和所有评估方法。ResUNet-34 默认评估 Source Only、TACT、TENT、CoTTA、SAR、ViDA 和 VPTTA，SegFormer-B0 支持前两种。`--rounds` 控制 TACT 连续遍历目标流的次数。`--sources` 接受字母或完整域名。可以用 `--epochs`、`--image-size` 和 `--workers` 改变训练配置，后续复用须使用相同设置。

**预检、恢复与权重来源**

- `--check` 检查所选阶段的依赖、设备、CSV、图像和掩膜路径、所需权重的关键层形状及已有任务记录，不启动训练或推理。只训练时仅检查所选源域，只测试时无需 ImageNet 初始化文件。数据指纹覆盖 CSV 内容，未对每张图像和掩膜的字节内容做哈希。
- `--mode test` 默认只接受本实验已有的自训权重。检查完成标记、源域、绝对路径、权重 SHA-256、种子、增强版本和训练参数。旧参数 `--weights auto` 等同于 `trained`。缺失或不匹配会报错。仅显式传入 `--mode test --weights published` 才会加载 `--models-root` 中的发布权重，结果独立写入 `<out>/<name>/published/`。
- 中断后用原命令重跑。默认每轮结束保存 `training_state.pt`，恢复模型、优化器、学习率调度器、最低训练损失以及 Python、NumPy 和 PyTorch 随机状态。`--state-every N` 修改保存间隔，`--keep-state` 保留已完成源域的状态文件。`--no-resume` 归档未完成的训练状态并从头开始，已完成且校验通过的源模型仍会复用。需要重新训练全部模型时使用新的 `--name`。
- 测试按源域和方法复用。已完成的任务校验权重、目标域顺序、CSV、样本数、随机种子、适配参数及指标文件，未完成的方法重新开始。不同设备、训练设置或文件路径适合使用独立的实验名。固定种子不能保证跨设备逐位复现。

**输出与汇总**

自训结果默认写入 `runs/benchmarks/<name>/<基准>/`。省略 `--name` 时，实验名由主干、种子及指定的轮数和分辨率组成。Windows 路径过长时建议指定较短的 `--out`。

| 相对路径 | 内容 |
| --- | --- |
| `experiment.json` | 最近一次调度参数、路径、环境版本和时间记录 |
| `models/<主干>/<源域>/` | 最后一轮及最低训练损失权重、完成标记 `train_complete.json` |
| `logs/<基准>/<主干>/train/` | 逐轮训练日志 |
| `test/trained/<基准>/<主干>/` | 各方法的 `complete.json`、原始指标和轮换汇总 |
| `train_summary.csv` | 各源域训练状态、权重 SHA-256、耗时和日志目录 |
| `results.csv` | 各源域、方法和轮次的 `sample_mean`，按目标样本数加权 |
| `results_average.csv` | 各方法按已完成源域等权平均，附实际与预期源域数 |
| 实验根目录的 `summary.csv` | 跨基准汇总，复核其他基准的历史任务后生成 |

分批添加源域或方法会保留已完成且设置兼容的结果。比较完整基准时，请确认每种方法的 `completed_sources` 与 `expected_sources` 一致。运行 `python -m unittest discover -s tests -v` 可复查调度、增强、断点及汇总逻辑。

### 完整源域轮换

单独运行 `rotate_benchmarks.py` 只做测试，默认从下表的源权重目录加载已有模型。需要自动训练时使用上一节的 `run_benchmarks.py`。每个源域加载对应的 `last-Res_Unet.pth`，每个方法独立启动，按下表顺序移除当前源域后评估其余域。同一轮换的在线状态沿目标流连续保留。源模型目录使用 TACT 的目录名和网络结构。

| 基准 | 源域顺序 | 默认数据目录 | 默认源权重目录 |
| --- | --- | --- | --- |
| 眼底 OPTIC | A RIM_ONE_r3、B REFUGE、C ORIGA、D REFUGE_Valid、E Drishti_GS | `data/fundus` | `models/fundus` |
| 前列腺 Prostate | A BIDMC、B BMC、C HK、D I2CVB、E RUNMC、F UCL | `data/ProstateSlice` | `models/ProstateSlice` |
| 息肉 polyp | A BKAI、B CVC-ClinicDB、C ETIS-LaribPolypDB、D Kvasir-SEG | `data/polyp` | `models/polyp` |

```powershell
python rotate_benchmarks.py all --check
python rotate_benchmarks.py all --device cuda:0
python rotate_benchmarks.py OPTIC --sources all --device cuda:0
python rotate_benchmarks.py OPTIC --sources C D E --methods source-only tact --device cpu --cpu-threads 8
```

`--sources` 可用字母或实际域名，默认遍历该基准全部源域。单基准可用 `--data` 和 `--models` 指定其他路径。CPU 上可显式传入 `--device cpu`。默认 ResUNet-34 跑 Source Only、TACT、TENT、CoTTA、SAR、ViDA、VPTTA。MRI 和息肉的五个额外对照沿用现有算法并适配单通道输出，VPTTA 按模型输入通道生成提示。这些是本项目的对照配置，TACT 作者的 Table 1、Table 2 对照超参数未在公开脚本中给出。SAR 和 ViDA 的实验配置可分别由 `--sar-reset-threshold` 和 `--vida-uncertainty` 指定。眼底 SegFormer-B0 对应 Source Only 和 TACT，可用 `--backbone segformer-b0 --rounds 3`。

预检检查 CSV、图像、标注和各自的源权重。实跑完成每个方法后会核对目标域顺序、样本数和轮数。重复相同命令会复用通过校验的任务，并重新运行未完成的任务。复用检查包括源权重和 CSV 的 SHA-256、分辨率、设备和轮数。汇总默认位于 `runs/rotations/<基准>/<主干>/`。

本地三个基准的数据及全部 15 份 ResUNet-34 官方源权重已通过预检。前列腺切片和 CSV 复用参考项目的 `data/ProstateSlice`，眼底和息肉数据来自作者提供的下载包。

- `rotation_domains.csv` 包含源域、目标域、逐域指标，以及 `sample_mean` 和 `domain_mean`。
- `rotation_sources.csv` 使用每个源域设置的逐图平均指标。
- `rotation_average.csv` 对各源域设置等权取平均，并标出完成的源域数和全基准源域数。若曾分别运行 A、B 或 C–E，用相同输出目录再次运行时汇总表会包含所有已完成源域，无需重跑。

息肉的轮换结果同时输出 `Enhanced_Align` 和 `Emax`。旧轮换任务的结果如果缺少 `Emax`，使用同一目录续跑时会重新执行该任务，从推理输出补算，并保留旧结果文件。

### 息肉 Emax 口径

TACT 论文 §4.1 和 Table 2 使用最大增强对齐度，并对 A–D 四个源域设置等权平均。Table 2 的 Source Only 四个 Emax 数值为 83.35、78.60、80.94、84.10，平均为 81.75。论文未给出扫描网格和概率归一化细节，作者公开脚本的 `Enhanced_Align` 先将预测二值化再评分。[TACT 论文](https://ieeexplore.ieee.org/document/11697811) [作者代码](https://github.com/M4cheal/TACT/blob/main/polyp/utils/metrics_polyp.py)

本地 `Emax` 参考标准动态 E-measure 的 256 个阈值。对推理的 sigmoid 概率直接计算 `floor(255 × p)`，扫描整数阈值 0 至 255，不对每张图额外做最小最大值归一化。每个目标域和每个源域设置分别在各自的图像集合上，先逐阈值平均所有图像的 E-measure，再取平均曲线的最大值。源域设置使用整条目标流的逐图平均曲线。`domain_mean` 另记录目标域 Emax 的等权平均，`rotation_average.csv` 使用四个源域设置的 Emax 等权平均。[动态 E-measure 口径](https://lartpang.github.io/PySODMetrics/metrics.html)

### 单源和源模型训练

先运行 Table 1 的眼底 Domain A。默认执行 Source Only 和 TACT，目标域依序为 REFUGE、ORIGA、REFUGE_Valid 和 Drishti_GS。TACT 的适配只使用测试图像，标注用于计算指标。

```powershell
python reproduce.py OPTIC --data data/fundus --models models/fundus --source RIM_ONE_r3
```

省略 `--source` 可遍历所有源域。以下命令分别运行另外两个基准，以及 Table 3 的三轮 SegFormer-B0 实验。三轮共享同一适配模型和记忆库。

```powershell
python reproduce.py Prostate --data data/ProstateSlice --models models/ProstateSlice
python reproduce.py polyp --data data/polyp --models models/polyp
python reproduce.py OPTIC --backbone segformer-b0 --data data/fundus --models models/fundus_segformer_b0 --rounds 3
```

如需重训源模型，使用 `--method train`，并将 `resnet34-333f7ec4.pth` 或 `segformer_b0_backbone_weights.pth` 放在 `--pretrained-root` 指定目录。训练会将 checkpoint 写入 `--models` 下对应的源域目录。

```powershell
python reproduce.py OPTIC --method train --data data/fundus --models models/fundus_retrained --source RIM_ONE_r3 --pretrained-root models/pretrained
```

## 结果核对

每次运行在 `runs/` 下写入日志和 `metrics.csv`，TACT 另保存逐图预测掩膜。CSV 中的 `domain_mean` 是各目标域指标的等权平均。眼底 `Dice` 还对视盘和视杯取平均。终端也保留了作者代码对所有目标样本直接取均值的输出。Dice、Enhanced Align 和 Structure Measure 使用百分数。

以下是论文的报告值，可用于核对真实数据结果。[论文](https://openaccess.thecvf.com/content/CVPR2026F/html/Ji_Wake_the_Sleeping_Weights_Sparsely-Activated_Continual_Test-Time_Adaptation_for_Medical_CVPRF_2026_paper.html)

| 实验 | 指标 | Source Only | TACT |
| --- | --- | ---: | ---: |
| OD/OC Domain A | Dice | 64.13 | 71.81 |
| OD/OC 全部源域 | Dice | 65.92 | 72.51 |
| 前列腺全部源域 | Dice | 45.81 | 59.15 |
| 息肉全部源域 | Dice / Emax / Sα | 67.96 / 81.75 / 77.75 | 71.13 / 83.94 / 79.58 |
| SegFormer-B0 三轮 | Dice | 68.98 | 72.71 / 73.87 / 74.01 |

实现按作者代码运行。例如，结构掩蔽使用 `1 - quantile(entropy, 0.1)`，论文描述的是熵的第 90 百分位。第二阶段的代码对反变换后的 logits 取均值后再应用 sigmoid，论文公式中的均值对象是概率。两阶段共享 AdamW 状态。当前样本使用第二阶段的模型推理，在下一次更新开始时才重新载入第一阶段保存的参数与缓冲区。

息肉结果使用 `Emax` 列对照 Table 2 的最大增强对齐度。`Enhanced_Align` 保留作者公开代码的二值评分口径。

## 眼底 Domain A 对比

```powershell
python reproduce.py OPTIC --method compare --source RIM_ONE_r3 --data data/fundus --models models/fundus
```

此命令按 `REFUGE → ORIGA → REFUGE_Valid → Drishti_GS` 跑一遍目标流。各方法单独加载同一个 `RIM_ONE_r3/last-Res_Unet.pth`，分辨率默认为 512×512，测试批大小为 1，各方法的在线状态在域之间连续保留。SAR 按自身的恢复规则重置。评估共用 `OPTIC/utils/metrics.py`，输出视盘 Dice、视杯 Dice、两者平均及四域等权平均。`comparison.csv` 在每种方法结束后追加结果，`protocol.json` 记录域顺序、分辨率、源权重 SHA-256 和设备。CPU 可加 `--device cpu --cpu-threads 4`。单独运行某个基线可用 `--method tent`、`cotta`、`sar`、`vida` 或 `vptta`。

TACT 作者只公开了 Source Only 和 TACT 的评估入口。下列版本以各方法公开实现为依据移植到同一 ResUNet-34，超参数和插入层是本项目的可核查选择。眼底视杯包含在视盘内，两个输出通道独立使用 sigmoid。因此 TENT 和 SAR 对两个通道分别计算二元熵，CoTTA 和 ViDA 使用逐通道二元交叉熵。真实标注只进入 Dice 和 ASD 的计算。[TACT 作者仓库](https://github.com/M4cheal/TACT)

| 方法 | 此实现的选择 |
| --- | --- |
| TENT | 默认使用二元熵和学习率 1e-4。使用当前图像的 BN 统计，每图一步 Adam，只更新 BN 的仿射参数，返回更新前预测。[官方实现](https://github.com/DequanWang/tent/blob/master/tent.py) |
| CoTTA | 全模型一步 Adam（7.5e-6）。用冻结源模型的逐通道置信度以 0.69 为阈值，在标准 EMA 教师预测与六视图对齐平均之间按像素选择，使用 0.5 二值伪标签。EMA 为 0.999，更新后随机恢复 1% 的权重。学习率、置信度阈值和恢复比例参考 SVDP 的分割 CoTTA。翻转及 0.75/1.25 缩放视图是眼底移植选择。[CoTTA 分割说明](https://github.com/qinenergy/cotta#segmentation-experiments) [分割参考代码](https://github.com/Anonymous-012/SVDP/blob/main/mmseg/apis/test.py) |
| SAR | 使用当前图像 BN 统计，排除 `res.layer4` 的仿射参数。把官方的样本筛选改为筛像素，两次前向都要求熵低于 `0.4×ln(2)`。SAM 半径 0.05，SGD 2.5e-4、动量 0.9，熵 EMA 小于 0.2 时恢复到源权重；无通过筛选的像素时跳过更新。[官方实现](https://github.com/mr-eggplant/SAR/blob/main/sar.py) |
| ViDA | 冻结源模型，只更新并 EMA 跟踪双分支适配器。用十个翻转/缩放视图对齐后的 logits 方差 ×0.1 估计不确定性，按 0.2 阈值调节两分支权重，限制最大调幅为 1。使用对称二元交叉熵，Adam 3e-4 参考论文分割实验，适配器 EMA 0.8 参考官方 ImageNet 配置。[ViDA 论文，§3.2–4.1](https://proceedings.iclr.cc/paper_files/paper/2024/file/d3e38662377dcce6203f4bb91b2a9b03-Paper-Conference.pdf) [公开代码](https://github.com/Yangsenqiao/vida/blob/main/imagenet/vida.py) [EMA 配置](https://github.com/Yangsenqiao/vida/blob/main/imagenet/cfgs/vit/vida.yaml) |
| VPTTA | 按官方眼底代码，每图优化一步低频幅度乘法提示。提示比例 0.01，AdaBN 预热参数 5，缓存 40、取 16 近邻、余弦权重温度 0.2，Adam 0.05（β₁=0.9、β₂=0.99）。保留每图提示重新初始化和 Adam 状态连续的行为，缓存容量固定为 40。[眼底入口](https://github.com/Chen-Ziyang/VPTTA/blob/main/OPTIC/vptta.py) [AdaBN](https://github.com/Chen-Ziyang/VPTTA/blob/main/OPTIC/utils/convert.py) |

### ViDA 插入层依据

公开 ViDA 代码在 Transformer 注意力的线性投影处加入并行高低秩分支，论文 §3.2 指定 CNN 可以使用 1×1 卷积投影。这里选用 ResUNet-34 解码器四个已有的通道投影 `up1.x_conv`、`up2.x_conv`、`up3.x_conv`、`up4.x_conv`。它们处理来自四个尺度的编码器跳跃连接，位于与上采样特征拼接之前，并且本身都是逐位置的 1×1 通道混合。每个投影保留原卷积，附加低秩 1 和宽度 `max(输入通道, 输出通道)` 的高容量分支。适配器上投影从零开始，因此加载同一源权重时初始输出相同。论文使用过源数据预热适配器，此处直接从同一个已发布的源 checkpoint 启动测试，未另外训练源侧适配器。这里的四个插入层是 ResUNet-34 移植设计，TACT 作者用于 Table 1 的 ViDA 插入层没有公开。[ViDA 插入代码](https://github.com/Yangsenqiao/vida/blob/main/imagenet/inject_vida.py)

### TENT 熵损失对照

`--method tent` 和 `--method compare` 中的 TENT 默认使用 `--tent-entropy binary` 和 `--adapt-lr 1e-4`。在眼底 Domain A 的 2×2 全量实验中，二元熵 `1e-4` 的逐图 Dice 为 64.53%，二元熵 `1e-3` 为 20.42%，三类熵 `1e-4` 为 64.45%。2×2 结果（`runs/tent-factorial/dice.csv`）

`--tent-entropy softmax3` 用 `[0, z_disc, z_disc + z_cup]` 为背景、视盘内且视杯外的区域、视杯构造三类 logits，再最小化 softmax 熵。这相当于把两个独立二元预测条件化到三个符合嵌套关系的状态。两个版本都使用更新前的原始 sigmoid 输出和阈值 0.5 计算 Dice。每次 TENT 运行同时生成 `foreground.csv`，记录逐图 Dice、适配损失和预测/标注的视盘、视杯覆盖率。

```powershell
python reproduce.py OPTIC --method tent --source RIM_ONE_r3 --data data/fundus --models models/fundus --tent-entropy softmax3 --adapt-lr 1e-4
python reproduce.py OPTIC --method tent --source RIM_ONE_r3 --data data/fundus --models models/fundus --tent-entropy binary --adapt-lr 1e-3
```

对照报告以 1,951 张图的逐图平均 Dice 为主要指标，并保留四域等权平均。历史二元熵 `1e-3` 的全量 Dice 来自原实验，其面积轨迹来自独立的 528 张前缀重放。

## 本地验证

以下包含历史实验记录。`runs/` 下的路径仅用于标明本地输出位置，结果文件未随仓库发布。

### 当前自训入口的回归检查

在 Windows、PyTorch 2.8.0 CPU 和隔离的测试依赖下，27 项单元与回归测试通过。核对了 OPTIC、Prostate 和 polyp 共 6,785 对图像与掩膜的文件头、尺寸及输入通道。同一基准内未发现跨域的重复路径或字节完全相同的图像。这项检查无法排除同一患者的不同图像或重新编码的副本。

以种子 42、64×64 的真实样本子集做了 25 个方法测试。OPTIC 的 A、B 域各训练两轮，A 域运行七种方法，B 域追加 Source Only 和 TACT。Prostate 和 polyp 各用 A 域训练一轮并运行七种方法。OPTIC SegFormer-B0 使用随机初始化的主干测试文件，训练一轮后运行 Source Only 和 TACT。核对了每个任务的检查点、目标顺序、种子、指标文件以及汇总均值。另在 OPTIC A 域中断并恢复训练，最终模型的 261 个状态张量与连续训练逐项一致。

以上仅验证执行流程。尚未验证完整 GPU 训练、SegFormer-B0 正式预训练权重或论文指标复现。下面的历史记录来自此前的独立实验。

### 历史验证与已发布权重的对照

在 Windows 和 PyTorch 2.14.1 CPU 环境中，用 64×64 合成样本验证了三个 ResUNet-34 任务和眼底 SegFormer-B0。四种组合均完成一轮源模型训练、Source Only 评估和两轮 TACT，并输出权重、分域指标和预测掩膜。眼底 ResUNet-34 还验证了 TIFF 的重复读取、两阶段掩码外权重保持不变，以及推理后的模型恢复。

眼底 Domain A 先取四域各两张图，在 512×512 下验证了七种方法的流程。已完成四域共 1,951 张图的全量比较，其中 TENT 使用 2×2 实验中二元熵、Adam 1e-4 的对应全量结果。汇总表的 `sample_mean` 按各域样本数加权，与作者代码的 `Mean Dice` 口径一致。Domain A 最终汇总（`runs/domain-a-full/dice_final.csv`） 原始日志（`runs/domain-a-full/console.log`）

| 方法 | 本地逐图平均 Dice（%） | Table 1（%） | 差值（百分点） |
| --- | ---: | ---: | ---: |
| Source Only | 64.13 | 64.13 | 0.00 |
| TENT | 64.53 | 68.40 | -3.87 |
| TACT | 71.96 | 71.81 | +0.15 |

### 眼底数据和 Domain B

本地眼底基准含五个官方预处理域及其 CSV，共 2,110 张图。各域样本数为 RIM_ONE_r3 159、REFUGE 400、ORIGA 650、REFUGE_Valid 800、Drishti_GS 101。五个域各自配有作者发布的 ResUNet-34 源权重。[TACT 数据和预训练权重说明](https://github.com/M4cheal/TACT#data-preparation)

Domain B 使用同一个 REFUGE 源权重，按 `RIM_ONE_r3 → ORIGA → REFUGE_Valid → Drishti_GS` 评估 1,710 张图。Source Only、TENT 和 TACT 使用 512×512 输入、批大小 1，并在各自进程中从源权重开始。TENT 继续使用 Domain A 确定的二元熵和 Adam 1e-4，沿整条流保留适配状态。结果按逐图均值对照论文，同时保留各目标域和眼底结构的 Dice。

Domain B 已在 CPU 上完成三种方法，TACT 保存了全部 1,710 张预测掩膜。实验入口保留了输入校验、协议记录和结果汇总。实验入口（`runs/domain-b-full/run.py`） 运行协议（`runs/domain-b-full/protocol.json`） 逐域 Dice（`runs/domain-b-full/dice.csv`） TENT 前景面积（`runs/domain-b-full/tent_foreground_by_domain.csv`）

| 目标域 | 样本数 | Source Only Dice（%） | TENT Dice（%） | TACT Dice（%） |
| --- | ---: | ---: | ---: | ---: |
| RIM_ONE_r3 | 159 | 74.01 | 78.28 | 75.00 |
| ORIGA | 650 | 73.42 | 68.99 | 79.88 |
| REFUGE_Valid | 800 | 74.21 | 84.84 | 77.53 |
| Drishti_GS | 101 | 79.95 | 59.79 | 82.91 |
| 逐图平均 | 1,710 | 74.23 | 76.73 | 78.51 |
| Table 1 | | 74.23 | 78.72 | 78.80 |

TENT 的逐图平均 Dice 比 Source Only 高 2.49 个百分点，其中视杯 Dice 从 66.40% 提高到 71.35%。分域结果显示，主要收益来自 REFUGE_Valid，ORIGA 和 Drishti_GS 的 Dice 分别下降 4.43 和 20.16 个百分点。Drishti_GS 的平均预测视杯覆盖率为 2.40%，标注为 7.28%。本轮验证截至 Domain B。

### SAR 和 ViDA 的 Domain A 对照

实验复用 Domain A 的作者源权重、512×512 输入和原始目标域顺序。每种方法独立加载同一份源权重，按原来的开关仍可复现历史比较。新参数可用于单独运行方法。SAR 的 `--sar-reset-threshold` 接受 `[0, ln(2)]` 内的恢复阈值。ViDA 的 `--vida-uncertainty probability_rms` 会用对齐的十个增强视图计算概率均方根偏差。各通道仍使用独立 sigmoid。每个像素分别计算两个二元概率向量的方差并对通道取平均，再对像素取平均并开平方。视图、两分支混合规则、插入层、优化器和损失保持原配置。实验沿用增强视图估计不确定性，原论文使用 MC Dropout。

SAR 的逐像素二元熵筛选使原版恢复阈值 0.2 在当前流程中反复触发。用类别最大熵比例换算到约 0.0201 后，前 64 张图仍全部发生恢复。校准实验采用相同前缀的无标签参考熵，在原版 SAR 的 64 个更新点计算筛选后熵的中位数，并取中位数的 20% 作为恢复阈值。分别评估原学习率和 SAR 论文附录的单图学习率。这个校准值来自 Domain A，用于检验恢复机制和学习率的影响。[SAR 论文](https://arxiv.org/pdf/2302.12400#page=19) [ViDA 论文](https://proceedings.iclr.cc/paper_files/paper/2024/file/d3e38662377dcce6203f4bb91b2a9b03-Paper-Conference.pdf#page=6)

实验脚本校验源权重与 CSV 哈希，分别输出逐图记录、逐域和样本加权 Dice、前景覆盖率，以及恢复次数或分支权重。可用同一个脚本继续尚未完成的条件。实验入口（`runs/sar-vida-diagnostics/run.py`） 实验协议（`runs/sar-vida-diagnostics/protocol.json`） 短流结果（`runs/sar-vida-diagnostics/prefix.csv`）

两组校准 SAR 在 Domain A 的 1,951 张图上都保留了全部更新。原学习率 2.5e-4 的 Dice 从 65.78% 提高到 66.63%，单图参考学习率 1.5625e-5 的 Dice 为 65.89%。恢复阈值为 0.0018950521014630796，来自前 64 张无标签图像的筛选后熵中位数。该阈值仅在 Domain A 验证。

ViDA 的概率均方根偏差版本全流没有裁剪分支权重。总体 Dice 从 64.37% 降到 53.54%。Drishti_GS 视杯 Dice 从 2.44% 降到 0.12%，平均预测视杯覆盖率为 0.0053%，标注覆盖率为 7.28%。该对照显示单独改变不确定性无法解决视杯退化。完整 Dice 对照（`runs/sar-vida-diagnostics/dice.csv`） 逐域诊断（`runs/sar-vida-diagnostics/diagnostics_by_domain.csv`）
