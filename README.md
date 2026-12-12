# MedSeg2D-ONN — Modular 2D Medical Image Segmentation Framework (CNN, Self-ONN & Cascaded)

[![License: MIT](https://img.shields.io/badge/License-MIT-teal.svg)](LICENSE)
[![Python 3.8+](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/Framework-PyTorch%20%2B%20SMP%20%2B%20Self--ONN-ee4c2c.svg)](#supported-architectures)
[![Sensors 2023](https://img.shields.io/badge/Sensors%202023-10.3390%2Fs23218890-indigo.svg)](https://doi.org/10.3390/s23218890)
[![ISMRM 2022](https://img.shields.io/badge/ISMRM%202022-Abstract%20%233201-purple.svg)](https://doi.org/10.58530/2022/3201)

**MedSeg2D-ONN** is a modular PyTorch 2D medical image segmentation toolkit originally developed for automated **liver segmentation from T1-weighted abdominal MRI** (*Sensors*, 2023; *ISMRM*, 2022) and engineered as a reusable CLI, Python library, and Jupyter/Colab notebook workflow. It unifies all **24 state-of-the-art encoder–decoder CNNs** benchmarked in the study, **Self-Organized Operational Neural Networks (Self-ONN / Super-ONN)**, custom UNet/DLA/Tiramisu architectures, 5-fold cross-validation training, and the **2-stage Cascaded Network for Handling Anatomical Ambiguity**.

> **Free to Use:** Code is released under the [MIT License](LICENSE) — completely free to use, modify, extend, and distribute. All reproduced figures and tables from Hossain et al., *Sensors* 2023, 23(21), 8890 are Open Access under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

---

## Study Overview & Methodology

![Figure 1: Automated T1-Weighted MRI Liver Segmentation Methodology](docs/figures/fig01_sensors-23-08890-g001.png)
*Figure 1. Flow diagram explaining the methodology for automated liver segmentation from T1-weighted MRI scans (Hossain et al., Sensors 2023).*

### Dataset & Anatomical Ambiguity (CHAOS T1-DUAL MRI)
- **Benchmark Dataset:** Public **CHAOS** (Combined Healthy Abdominal Organ Segmentation) Grand Challenge dataset — **20 patients (647 axial T1-DUAL in-phase MRI slices)** with expert-annotated liver masks.
- **Why T1-Weighted MRI:** T1 relaxation times create strong soft-tissue/fat contrast around abdominal organs (Table 1), yet slices from the inferior liver and upper right kidney exhibit anatomical ambiguity and small liver areas (Figures 2–3).

#### Table 1. Average T1 and T2 Relaxation Time (msec) for 1.5 T and 3.0 T MRI Scans

| Tissue | 1.5 T — T1 (msec) | 1.5 T — T2 (msec) | 3.0 T — T1 (msec) | 3.0 T — T2 (msec) |
|---|---:|---:|---:|---:|
| Kidney | 966–1412 | 85–87 | 1142–1545 | 76–81 |
| Liver | 586 | 46 | 809 | 34 |
| Spleen | 1057 | 79 | 1328 | 79 |
| Lipid | 343 | 58 | 382 | 68 |

![Figure 2: Abdominal Anatomy and Segmentation Ambiguity](docs/figures/fig02_sensors-23-08890-g002.png)
*Figure 2. Superficial visualization of relevant abdominal anatomy for describing underlying ambiguity in the segmentation task.*

![Figure 3: Axial MRI Slices Across Distinct Liver Views](docs/figures/fig03_sensors-23-08890-g003.png)
*Figure 3. Visualization of MRI slices from (a) upper pole of the kidney, (b) inferior part of the liver, (c) middle part of the liver, and (d) superior part of the liver across dataset representations.*

### Cross-Validation, Augmentation & Image Enhancement
- **5-Fold Cross-Validation:** Slices are resized to **256 × 256**, Z-score normalized (or `[-1, 1]` scaled for Self-ONN), and split across 5 folds with training-set geometric augmentation (Figure 4).
- **Image Enhancement Benchmark:** Three input representations were evaluated — **Original**, **Three Channel** (`matlab_fold_utils/Original_to_3CH.m`), and **Gamma Corrected** ($\lambda = 0.5$, clamping $f(x,y) > 200 \rightarrow 255$; Figure 5).
- **Training Protocol:** Adam optimizer ($\text{lr} = 10^{-4}$), `ReduceLROnPlateau` (patience 10 epochs), early stopping (patience 20 epochs, max 100 epochs per fold), binary/multi-class `DiceLoss`, `BCELoss`, `CompoundLoss`, `CrossEntropy`, or `FocalLoss`.

![Figure 4: Fold Creation and Training-Set Augmentation](docs/figures/fig04_sensors-23-08890-g004.png)
*Figure 4. Flow diagram explaining the methodology for fold creation and augmentation in the training set.*

![Figure 5: Image Enhancement Techniques](docs/figures/fig05_sensors-23-08890-g005.png)
*Figure 5. Visualization of image enhancement techniques evaluated in the study.*

### Investigated Architectures & Cascaded Network Design
- **24 Generalized Benchmark Networks (Figure 6):** 8 ImageNet-pretrained backbones (`DenseNet201`, `DenseNet161`, `DenseNet121`, `ResNet152`, `ResNet50`, `ResNet18`, `Inception-ResNet-v2`, `Inception-v4`) × 3 segmentation decoders (`UNet++`, `UNet`, `FPN`).
- **Cascaded Network for Handling Anatomical Ambiguity (Figure 7):** A **Generalized Network** (`DenseNet201–UNet++`) predicts an initial mask and counts white foreground pixels $k$:
  - **Absent:** $k = 0$
  - **Small / Constrained:** $1 \le k \le 750$
  - **Large:** $k > 750$
  - Whenever $k \le 750$ (small/constrained or null liver content), the slice is automatically routed to a **Specialized Network** (`ResNet18–UNet`) trained specifically on small-liver slices.

![Figure 6: Investigated Segmentation Network Architectures](docs/figures/fig06_sensors-23-08890-g006.png)
*Figure 6. Network architectures of different segmentation networks and investigation frameworks (varying depths of pretrained dense, residual, and inception encoder backbones for UNet++, UNet, and FPN).*

![Figure 7: Cascaded Network for Handling Anatomical Ambiguity](docs/figures/fig07_sensors-23-08890-g007.png)
*Figure 7. Cascaded network for handling anatomical ambiguity: the generalized network predicts an initial mask; if the predicted white pixel count indicates constrained or null liver content ($k \le 750$), the input slice is fed into the specialized network.*

---

## Published Benchmark Results (*Sensors*, 2023)

### Table 2. Generalized Approach — 24 Benchmark Networks Across Three Image Representations

| Architecture | Backbone | Orig. Acc. (%) | Orig. IoU (%) | Orig. DSC (%) | 3-Ch Acc. (%) | 3-Ch IoU (%) | 3-Ch DSC (%) | Gamma Acc. (%) | Gamma IoU (%) | Gamma DSC (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **UNet++** | **DenseNet201** | **99.73** | **91.00** | **94.30** | 99.60 | 88.95 | 92.35 | 99.42 | 89.28 | 91.91 |
| UNet++ | DenseNet161 | 99.68 | 89.78 | 93.06 | 99.71 | 89.60 | 92.95 | 99.66 | 87.00 | 90.30 |
| UNet++ | DenseNet121 | 99.43 | 89.17 | 92.57 | 99.66 | 90.08 | 93.40 | 99.56 | 87.58 | 90.92 |
| UNet++ | ResNet152 | 99.70 | 89.79 | 93.13 | 99.67 | 87.97 | 91.34 | 99.70 | 89.00 | 92.33 |
| UNet++ | ResNet50 | 99.70 | 90.42 | 93.81 | 99.68 | 89.54 | 92.98 | 99.66 | 88.13 | 91.64 |
| UNet++ | ResNet18 | 99.70 | 89.73 | 93.08 | 99.70 | 89.63 | 93.01 | 99.63 | 84.55 | 88.50 |
| UNet++ | Inception-ResNet-v2 | 99.71 | 89.16 | 92.57 | 99.65 | 88.31 | 92.10 | 99.70 | 89.60 | 91.98 |
| UNet++ | Inception-v4 | 99.70 | 87.98 | 91.29 | 99.68 | 89.23 | 92.62 | 99.70 | 89.79 | 92.16 |
| UNet | DenseNet201 | 99.76 | 89.98 | 93.22 | 99.72 | 88.77 | 92.13 | 99.78 | 88.74 | 92.18 |
| UNet | DenseNet161 | 99.57 | 90.48 | 93.84 | 99.43 | 90.08 | 93.60 | 99.45 | 87.58 | 90.92 |
| UNet | DenseNet121 | 99.43 | 89.88 | 93.27 | 99.66 | 89.48 | 92.90 | 99.64 | 87.04 | 90.31 |
| UNet | ResNet152 | 99.69 | 89.46 | 92.97 | 99.67 | 88.66 | 92.25 | 99.67 | 88.91 | 92.35 |
| UNet | ResNet50 | 99.68 | 87.48 | 90.93 | 99.66 | 85.49 | 89.01 | 99.68 | 88.79 | 92.36 |
| UNet | ResNet18 | 99.67 | 88.16 | 91.83 | 99.67 | 86.83 | 90.38 | 99.68 | 88.77 | 92.31 |
| UNet | Inception-ResNet-v2 | 99.66 | 87.68 | 91.41 | 99.68 | 88.20 | 91.80 | 99.70 | 87.81 | 91.32 |
| UNet | Inception-v4 | 99.68 | 88.64 | 92.34 | 99.70 | 90.68 | 93.47 | 99.62 | 87.89 | 91.71 |
| FPN | DenseNet201 | 99.65 | 89.45 | 92.83 | 99.36 | 89.50 | 92.97 | 99.47 | 88.33 | 91.87 |
| FPN | DenseNet161 | 99.70 | 89.38 | 92.77 | 99.66 | 89.32 | 93.00 | 99.53 | 88.11 | 91.85 |
| FPN | DenseNet121 | 99.47 | 87.52 | 91.08 | 99.47 | 89.39 | 92.94 | 99.71 | 86.91 | 90.49 |
| FPN | ResNet152 | 99.66 | 88.49 | 92.08 | 99.67 | 88.90 | 92.59 | 99.68 | 87.85 | 91.46 |
| FPN | ResNet50 | 99.69 | 89.01 | 92.52 | 99.65 | 88.15 | 91.88 | 99.66 | 88.76 | 92.40 |
| FPN | ResNet18 | 99.68 | 88.33 | 91.91 | 99.66 | 88.10 | 91.95 | 99.67 | 88.58 | 92.33 |
| FPN | Inception-ResNet-v2 | 99.61 | 87.03 | 91.46 | 99.67 | 88.17 | 92.08 | 99.65 | 88.52 | 92.39 |
| FPN | Inception-v4 | 99.62 | 85.52 | 90.85 | 99.66 | 88.64 | 92.55 | 99.66 | 88.64 | 92.55 |

![Figure 8: DenseNet Backbone Qualitative Predictions](docs/figures/fig08_sensors-23-08890-g008.png)
*Figure 8. Visualization of predicted masks from networks with DenseNet backbones for sample axial slices showing (a) middle part of the liver and (b) inferior part of the liver.*

![Figure 9: Selected Network Predictions Across Large, Small, and Absent Liver Content](docs/figures/fig09_sensors-23-08890-g009.png)
*Figure 9. Visualization of predicted masks from selected networks for sample slices in (a) middle part of the liver (large liver content), (b) inferior part of the liver (small liver content), and (c) upper pole of the kidney (no liver content).*

### Table 3. Per-Fold Slice Distribution and Observed Generalized DSC Across Axial Anatomical Views

| Fold | Middle Liver (Large) Train % | Test % | DSC (%) | Superior Liver (Medium) Train % | Test % | DSC (%) | Inferior Liver (Small) Train % | Test % | DSC (%) | Upper Kidney (Absent) Train % | Test % | DSC (%) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 7.74% | 19.38% | 97.03% | 45.63% | 34.89% | 95.33% | 12.71% | 16.28% | 81.95% | 34.12% | 29.46% | 100.00% |
| 2 | 7.73% | 11.63% | 95.75% | 44.36% | 41.86% | 95.11% | 13.25% | 11.63% | 82.64% | 34.66% | 34.88% | 95.55% |
| 3 | 6.69% | 17.83% | 96.17% | 43.43% | 41.86% | 95.20% | 11.79% | 12.40% | 78.13% | 35.85% | 30.23% | 97.43% |
| 4 | 7.67% | 10.85% | 95.70% | 43.26% | 42.63% | 95.23% | 14.90% | 9.30% | 80.20% | 34.18% | 37.21% | 97.91% |
| 5 | 6.86% | 16.79% | 97.35% | 44.25% | 38.17% | 93.90% | 14.15% | 9.16% | 82.46% | 34.75% | 35.88% | 94.78% |

### Table 4. Specialized Network Performance on Small-Liver-Content Slices (vs. Best Generalized Baseline: 99.76% Acc., 70.74% IoU, 80.88% DSC)

| Architecture | Backbone | Specialized Acc. (%) | Specialized IoU (%) | Specialized DSC (%) |
|---|---|---:|---:|---:|
| **UNet** | **ResNet18** | **99.64** | **77.00** | **86.22** |
| UNet | ResNet50 | 99.81 | 72.06 | 80.94 |
| UNet | ResNet152 | 99.78 | 70.00 | 79.73 |
| UNet | Inception-ResNet-v2 | 99.70 | 72.73 | 81.72 |
| UNet++ | ResNet18 | 99.78 | 71.71 | 78.38 |
| UNet++ | ResNet50 | 99.76 | 71.62 | 80.96 |
| UNet++ | ResNet152 | 99.80 | 71.89 | 81.02 |
| UNet++ | Inception-ResNet-v2 | 99.78 | 75.58 | 84.03 |
| FPN | ResNet18 | 99.80 | 71.20 | 82.04 |
| FPN | ResNet50 | 99.77 | 69.75 | 79.77 |
| FPN | ResNet152 | 99.78 | 71.86 | 81.20 |
| FPN | Inception-ResNet-v2 | 99.80 | 70.92 | 80.41 |

![Figure 10: Generalized vs. Specialized Predictions on Small Liver Content Slices](docs/figures/fig10_sensors-23-08890-g010.png)
*Figure 10. Comparison of predicted masks from the generalized and specialized networks for sample MRI slices with small liver content.*

### Table 5. Best Generalized Network vs. Proposed Cascaded Network

| Experiment | Accuracy (%) | IoU (%) | DSC (%) |
|---|---:|---:|---:|
| Generalized Network (`DenseNet201–UNet++`) | 99.73% | 91.00% | 94.30% |
| **Proposed Cascaded Network (`DenseNet201–UNet++` → `ResNet18–UNet`)** | **99.70%** | **92.10%** | **95.15%** |

### Table 6. Comparison with Prior Studies on the Same CHAOS T1-DUAL Test Set

| Authors | Methodology & Approach | DSC (%) |
|---|---|---:|
| X. Zhong et al. | Deep action learning with 3D UNet | 80.60 ± 5.30% |
| P. Pandey et al. | Contrastive Semi-Supervised Learning Approach with UNet | 85.90% |
| D. Mitta et al. | W-Net with attention gates | 88.12% |
| J. Hong et al. | Source-Free Unsupervised UNet | 88.40% |
| X. Wang et al. | Bidirectional Searching Neural Net | 89.80% |
| S. Mulay et al. | Mask R-CNN | 80.00% |
| S. Mulay et al. | Geometric Edge Enhancement-based Mask R-CNN | 91.00% |
| L. Zbinden et al. | nnUNet | 93.60% |
| **Proposed (Hossain et al., 2023)** | **Cascaded Network for Handling Anatomical Ambiguity** | **95.15%** |

---

## Supported Architectures

1. **All 24 *Sensors* (2023) Benchmark Models (`8 Encoders × 3 Decoders`):** `Resnet18`, `Resnet50`, `Resnet152`, `inceptionv4`, `Inceptionresnetv2`, `Densenet121`, `Densenet161`, `Densenet201` × `UNet`, `UnetPlusPlus`, `FPN` (plus dynamic `<encoder>*<Decoder>` syntax such as `densenet201*UnetPlusPlus` with optional `scse` decoder attention).
2. **Self-ONN & Super-ONN Models (`medseg2d/models/selfonn.py`, `selfonn_unet.py`):** `Self_UNet`, `SelfUNet_compact`, `SelfUNet_super_compact`, `SuperUNet_super_compact`, `Super_FPN`, `Attention_Super_FPN` (configurable Taylor polynomial order `q_order`, `up_q_order`, `out_q_order`, and `ONN=True` `[-1, 1]` input scaling).
3. **Custom PyTorch 2D CNN Architectures:** `UNet`, `UNet_org`, `M_UNet`, `K_UNet`, `UNet_2Plus`, `UNet_3Plus`, `MultiResUNet`, `DenseNet103_Tiramisu`, `dla34up`, `dla60up`, `dla102up`, `dla169up`.

---

## Installation & Quickstart

```bash
pip install -e ".[torch]"
medseg2d list-models
```

### Option A — Interactive Jupyter / Colab Runner Notebook
Open [`notebooks/MedSeg2D_Workflow.ipynb`](notebooks/MedSeg2D_Workflow.ipynb) to prepare 5-fold splits, select any of the 24 CNN or Self-ONN models, run training, execute single-stage or cascaded inference, and evaluate predictions cell-by-cell.

### Option B — Command-Line Tool (`medseg2d`)

```bash
# 1. Create 5-fold cross-validation splits from RawData/{images,masks}
medseg2d prepare-folds --raw-dir ./RawData --output-dir ./Data --folds 5 --val-ratio 0.1

# 2. Generate a starter JSON experiment config
medseg2d init-config -o experiment_config.json

# 3. Train across folds (saves best checkpoints, learning curves, CSV/Excel summary & masks)
medseg2d train --config experiment_config.json

# 4. Run single-stage inference
medseg2d predict \
  --checkpoint ./Results/Densenet201_UnetPlusPlus_T1Liver/Densenet201_UnetPlusPlus_T1Liver_fold_1_best.pt \
  --input-dir ./Data/Test/fold_1/images \
  --output-dir ./PredMasks

# 5. Run 2-stage Cascaded Inference (Fig. 7 & Eq. 12: route slices with k <= 750 px to specialized model)
medseg2d predict-cascaded \
  --generalized-ckpt Densenet201_UnetPlusPlus_fold_1_best.pt \
  --specialized-ckpt Resnet18_UNet_small_fold_1_best.pt \
  --input-dir ./Data/Test/fold_1/images \
  --output-dir ./CascadedMasks \
  --pixel-threshold 750

# 6. Evaluate predicted masks against ground truth (DSC, IoU, Accuracy)
medseg2d eval --gt-dir ./Data/Test/fold_1/masks --pred-dir ./CascadedMasks --save-csv eval_fold_1.csv
```

---

## Repository Structure

```text
MedSeg2D-ONN/
├── medseg2d/
│   ├── config.py                     # Default CHAOS T1-DUAL config & JSON I/O
│   ├── data/
│   │   ├── dataset.py                # SegData, TestData, Fold_Splitter_Class
│   │   └── transforms.py             # Paired Scale, Rotate, HorizontalFlip augmentations
│   ├── models/
│   │   ├── registry.py               # Model_Factory_Class (24 paper models + Self-ONN + custom CNNs)
│   │   ├── selfonn.py                # SelfONN1d/2d, SuperONN1d/2d, TransposeSelfONN2d
│   │   ├── selfonn_unet.py           # Self_UNet, Super_FPN, Attention_Super_FPN, compact variants
│   │   └── *.py                      # UNet, UNet++/3+, MultiResUNet, Tiramisu, DLA-Up
│   ├── losses/
│   │   ├── segmentation_losses.py    # DiceLoss, CompoundLoss
│   │   └── weighted_focal_loss.py    # WeightedFocalLoss
│   ├── engine/
│   │   ├── trainer.py                # Segmentation_Trainer_Class (5-fold CV trainer)
│   │   ├── predictor.py              # Segmentation_Predictor_Class & Cascaded_Segmentation_Pipeline_Class
│   │   ├── evaluator.py              # Mask_Evaluator_Class
│   │   └── metrics.py                # DSC, IoU, Pixel Accuracy
│   └── cli.py                        # Unified `medseg2d` CLI
├── notebooks/
│   └── MedSeg2D_Workflow.ipynb       # Linear Jupyter/Colab notebook runner
├── docs/
│   └── figures/                      # All 10 Open-Access (CC BY 4.0) figures from Sensors 2023
├── matlab_fold_utils/                # Original MATLAB 5-fold & 3-CH helper scripts
├── pyproject.toml
├── requirements.txt
├── LICENSE                           # MIT License (free to use)
└── README.md
```

---

## Citations & Associated Publications

If you use **MedSeg2D-ONN** or build upon this work, please cite our journal article and conference abstract:

1. **Hossain, M. S. A.**, Gul, S., Chowdhury, M. E. H., Khan, M. S., Sumon, M. S. I., Bhuiyan, E. H., Khandakar, A., Hossain, M., Sadique, A., Al-Hashimi, I., Ayari, M. A., Mahmud, S., & Alqahtani, A. (2023). Deep Learning Framework for Liver Segmentation from T1-Weighted MRI Images. *Sensors*, 23(21), 8890. https://doi.org/10.3390/s23218890 ([PMC10650219](https://pmc.ncbi.nlm.nih.gov/articles/PMC10650219/))
2. **Hossain, M. S. A.**, Chowdhury, M. E. H., Bhuyian, E. H., Rahman, T., Mahbub, Z. B., Khandakar, A., Tahir, A., Hossain, M. S., & Khan, M. S. (2022). Deep learning based liver segmentation using T1 weighted abdominal MRI. *Proceedings of the Joint Annual Meeting ISMRM-ESMRMB & ISMRT 31st Annual Meeting*, Abstract #3201. https://doi.org/10.58530/2022/3201 ([ISMRM Archive](https://archive.ismrm.org/2022/3201.html))

```bibtex
@article{hossain2023liver_sensors,
  author  = {Hossain, Md. Sakib Abrar and Gul, Sidra and Chowdhury, Muhammad E. H. and Khan, Muhammad Salman and Sumon, Md. Shaheenur Islam and Bhuiyan, Enamul Haque and Khandakar, Amith and Hossain, Maqsud and Sadique, Abdus and Al-Hashimi, Israa and Ayari, Mohamed Arselene and Mahmud, Sakib and Alqahtani, Abdulrahman},
  title   = {Deep Learning Framework for Liver Segmentation from T1-Weighted MRI Images},
  journal = {Sensors},
  year    = {2023},
  volume  = {23},
  number  = {21},
  pages   = {8890},
  doi     = {10.3390/s23218890}
}

@inproceedings{hossain2022liver_ismrm,
  author    = {Hossain, Md Sakib Abrar and Chowdhury, Muhammad E. H. and Bhuyian, Enamul H. and Rahman, Tawsifur and Mahbub, Zaid B. and Khandakar, Amith and Tahir, Anas and Hossain, Md Shafayet and Khan, M. Salman},
  title     = {Deep learning based liver segmentation using T1 weighted abdominal MRI},
  booktitle = {Proceedings of the Joint Annual Meeting ISMRM-ESMRMB \& ISMRT 31st Annual Meeting},
  year      = {2022},
  pages     = {3201},
  doi       = {10.58530/2022/3201}
}
```

## License

MIT License — completely free to use, modify, and distribute. See [LICENSE](LICENSE). Figures reproduced from Hossain et al. (*Sensors* 2023) under CC BY 4.0.
