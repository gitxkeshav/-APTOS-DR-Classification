# Diabetic Retinopathy Prediction — Arvind Eye Care System

## Overview
This project uses the **APTOS-2019 Blindness Detection** dataset to predict the severity of Diabetic Retinopathy (DR) from retinal fundus images. It is a multi-class classification task with 5 severity levels.

## DR Severity Levels
| Level | Description |
|-------|-------------|
| 0 | No DR |
| 1 | Mild |
| 2 | Moderate |
| 3 | Severe |
| 4 | Proliferative DR |

## Dataset
- **Source:** [APTOS 2019 Blindness Detection (Kaggle)](https://www.kaggle.com/c/aptos2019-blindness-detection)
- **Total Samples:** 2930 retinal images
- **Input:** RGB fundus images resized to 128×128
- **No resampling, oversampling, or augmentation** was applied (original distribution used)

## Models Used
| Model | Type |
|-------|------|
| Custom CNN | Benchmark model (built from scratch) |
| ResNet18 (pretrained) | Comparison model (ImageNet weights) |

## Experiments & Results

### CNN Benchmark — 5-Fold Cross-Validation
| Metric | Score |
|--------|-------|
| Average Accuracy | 69.93% |
| Macro F1 | 0.31 |

### Step 7a — ResNet18, 5-Fold Cross-Validation
| Metric | Score |
|--------|-------|
| Average Accuracy | 80.14% |
| Macro F1 | 0.62 |

### Step 7b — ResNet18, Class-wise 80:20 Split
| Metric | Score |
|--------|-------|
| Accuracy | 75.98% |
| Macro F1 | 0.57 |

### Step 7c — ResNet18, Class-wise Split (5-Iteration Average)
| Metric | Score |
|--------|-------|
| Average Accuracy | 79.45% |
| Macro F1 | 0.63 |

## Key Findings
- ResNet18 significantly outperformed the custom CNN benchmark across all metrics
- Both models struggled with minority classes (Mild, Severe, Proliferative) due to class imbalance
- Class-wise splitting (7b/7c) ensured proportional representation in train/test sets

## Tech Stack
- Python, PyTorch, torchvision
- scikit-learn, pandas, matplotlib, seaborn
- Kaggle (GPU T4)

## How to Run
1. Open the notebook on [Kaggle](https://www.kaggle.com)
2. Add the APTOS 2019 dataset
3. Enable GPU accelerator
4. Run all cells
