# TACT Reproduction

This repository reproduces [Wake the Sleeping Weights: Sparsely-Activated Continual Test-Time Adaptation for Medical Image Segmentation](https://openaccess.thecvf.com/content/CVPR2026F/html/Ji_Wake_the_Sleeping_Weights_Sparsely-Activated_Continual_Test-Time_Adaptation_for_Medical_CVPRF_2026_paper.html) by Ji et al. (CVPR 2026 Findings).
It builds on the [authors' PyTorch implementation](https://github.com/M4cheal/TACT/tree/90d15bc8b86fe907b7a3e7f0d00c469f00d223ea) at `90d15bc`.

![TACT overview from the original paper](Overview.png)

## Train and evaluate

Follow the [reproduction guide in Chinese](REPRODUCE.md) to install the
[runtime dependencies](requirements-runtime.txt), prepare the datasets and
place the ImageNet backbone weights in `models/pretrained/`. Datasets, weights
and experiment outputs are excluded from Git.

From the repository root, check the OPTIC setup and run source A:

```bash
python run_benchmarks.py OPTIC --sources A --methods source-only tact --weights trained --device cuda:0 --seed 0 --name tact_official --check
python run_benchmarks.py OPTIC --sources A --methods source-only tact --weights trained --device cuda:0 --seed 0 --name tact_official
```

[run_benchmarks.py](run_benchmarks.py) trains one model per source and loads
the same verified checkpoint into each evaluation process. Repeat the command
to resume. Omit `--sources A` for all sources. Other benchmark choices are
`Prostate`, `polyp` and `all`. Results are written under
`runs/benchmarks/tact_official/`. For separate stages use
[reproduce.py](reproduce.py) and [rotate_benchmarks.py](rotate_benchmarks.py).

## Reproduction scope

- `tact` retains the upstream adaptation logic. This project adds device and
  path handling, per-domain metrics and reproducible experiment scheduling.
- OPTIC and Prostate source training apply paired image and mask transforms.
  Report self-trained checkpoints separately from the authors' published weights.
- ResUNet-34 also supports local ports of TENT, CoTTA, SAR, ViDA and VPTTA.
  Omit `--methods` to include all supported methods. SegFormer-B0 is available
  on OPTIC for Source Only and TACT.
- The tag `upstream-tact-90d15bc` records the source import with local ignore
  rules. The tag `v1.0.0` records the unified reproduction workflow.

Run the [regression tests](tests) in the configured environment:

```bash
python -m unittest discover -s tests -v
```

## Data Preparation

The preprocessed OD/OC and polyp data can be downloaded from the [Google Drive](https://drive.google.com/drive/folders/1axgu3-65un-wA_1OH-tQIUIEHEDrnS_-?usp=drive_link) provided by [VPTTA](https://github.com/Chen-Ziyang/VPTTA).

For prostate segmentation, the authors use the data preprocessed by [SynFoC](https://github.com/MQinghe/SynFoC) and generate the corresponding CSV files. The authors' prepared data and CSV files can be downloaded from [Google Drive](https://drive.google.com/file/d/1b1qsZ5ZkkbSDD8VBYV8As8RsMYVeQQv-/view?usp=sharing).

## Citation ✏️

If this code is helpful for your research, please cite:

```bibtex
@InProceedings{Ji_2026_CVPR,
    author    = {Ji, Jianhang and Cheng, Zhiming and Zhao, Jianxiang and Ma, Bingtao and Chen, Hao and Gao, Yuhan and Zhang, Lian and Ying, Zuobin and Wang, Shuai},
    title     = {Wake the Sleeping Weights: Sparsely-Activated Continual Test-Time Adaptation for Medical Image Segmentation},
    booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR) Findings},
    month     = {June},
    year      = {2026},
    pages     = {7799-7809}
}
```

## Acknowledgement

Parts of the code are based on the PyTorch implementations of [VPTTA](https://github.com/Chen-Ziyang/VPTTA) and [SaRA](https://github.com/sjtuplayer/SaRA). We also thank [SynFoC](https://github.com/MQinghe/SynFoC) for providing the preprocessed prostate data.
