# Philippine Peso Coin Detection and Value Counting Under Overlap and Low Light

**CSC173 Intelligent Systems Final Project**  
*Mindanao State University - Iligan Institute of Technology*  
**Student:** Andrey Gwynn N. Monsanto, 2021-2028  
**Semester:** AY 2026-2027 Sem 1  
[![Python](https://img.shields.io/badge/Python-3.8+-blue)](https://python.org) [![PyTorch](https://img.shields.io/badge/PyTorch-2.0-orange)](https://pytorch.org) [![Ultralytics YOLO](https://img.shields.io/badge/YOLO-v8n%20%7C%2011n-00FFFF)](https://docs.ultralytics.com)

---

## Abstract
Manually counting mixed Philippine Peso coins in everyday transactions—such as jeepney fares, market stalls, and small retail change—is slow and prone to human error. This challenge is amplified by the Bangko Sentral ng Pilipinas (BSP) New Generation Currency (NGC) coin series, where **₱1, ₱5, and ₱10** share nearly identical nickel-plated silver finishes, leaving only the bi-metallic **₱20** visually distinct. This project presents a real-time deep computer vision pipeline that detects NGC **₱1, ₱5, ₱10, and ₱20** coins (excluding old-series and centavo coins) and automatically computes their total peso value (`Σ count × value`). We construct a leak-free **582-image dataset (3,055 labeled coins)** combining **365 cleaned public Roboflow images** with **217 custom iPhone photographs** captured across normal, overlapping, and low-light conditions, including **23 coin-free hard-negative background photos** to suppress false positives on patterned surfaces. We fine-tune and benchmark **YOLOv8n** (`3.14M` parameters) against **YOLO11n** (`2.61M` parameters) on a Google Colab T4 GPU using identical splits and augmentations. On the 84-image test set, **YOLOv8n** achieved **62.1% mAP@0.5**, **29.8% Exact Total Value Accuracy** (over 3× higher than the earlier `9.4%` unrefined run), **₱18.42 MAE**, and **114.3 FPS**, reaching **77.3% mAP@0.5**, **45.5% Exact Value Accuracy**, and **₱8.40 MAE** on normal scenes and **98.3% AP@0.5** on **₱20**. **YOLO11n** ran faster at **164.0 FPS** (`6.1 ms`) with higher recall (`72.7%`) and exact coin count (`46.4%`). A Gradio web and mobile live-camera demo is deployed alongside complete robustness analyses under overlap and controlled low-light darkening.

---

## Table of Contents
- [Introduction](#introduction)
- [Related Work](#related-work)
- [Methodology](#methodology)
- [Experiments & Results](#experiments--results)
- [Discussion](#discussion)
- [Ethical Considerations](#ethical-considerations)
- [Conclusion](#conclusion)
- [Installation](#installation)
- [References](#references)
- [GitHub Pages](#github-pages)

---

## Introduction

### Problem Statement
In the Philippines—including daily commutes and micro-retail businesses in Iligan City—cash transactions heavily rely on loose coins. Counting piles of mixed change by hand is tedious, error-prone, and difficult under dim lighting or when coins overlap. Unlike older BSP coin series that had distinct bronze/gold colors, modern New Generation Currency (NGC) **₱1, ₱5, and ₱10** coins are all nickel-plated steel (silver-gray), differing mainly by subtle diameter changes, edge reeding, and embossed markings. Without an automated vision system, distinguishing these coins quickly in messy, real-world conditions remains difficult.

### Objectives
- Build a clean, leak-free dataset of NGC Philippine Peso coins (**₱1, ₱5, ₱10, ₱20**) covering **Normal, Overlap, Low-Light, and Overlap + Low-Light** conditions.
- Fine-tune and fairly compare two lightweight, edge-ready object detectors: **YOLOv8n** and **YOLO11n**.
- Integrate automatic **total peso value counting** (`Σ count × value`) with validation-tuned confidence and NMS IoU thresholds.
- Quantify model robustness under **overlapping coins** and **controlled gamma low-light darkening** (`Gamma 1.0 → 3.0`).
- Deploy an interactive **Gradio web and mobile camera demo** supporting both photo upload and live streaming.

![Dataset Sample](images/dataset_sample.png)

---

## Related Work
- **Single-Stage Real-Time Object Detection (YOLOv8 & YOLO11):** Jocher et al. [1] introduced YOLOv8 and YOLO11 with anchor-free decoupled heads and lightweight nano architectures (`~2.6M–3.1M` parameters), achieving real-time inference speeds suitable for mobile and edge deployment.
- **Transfer Learning for Small Custom Datasets:** Fine-tuning detectors initialized from large-scale pre-trained benchmarks such as MS COCO [2] and ImageNet [3] reduces overfitting and accelerates convergence when domain-specific labeled data is limited (hundreds rather than tens of thousands of images).
- **Research Gap:** Existing public Philippine coin benchmarks focus mostly on isolated, well-lit, top-down coins and often mix discontinued old-series coins or centavos. This project specifically targets **active NGC coins only** and evaluates both **detection accuracy (`mAP`)** and **strict image-level exact peso value counting** under realistic **overlap and low-light** stress tests.

---

## Methodology

### Dataset
- **Public Source:** `coin-detection-6ybsj` (Roboflow Universe) [4] — filtered from `800+` raw images down to **365 clean NGC images** (`258` train, `53` val, `54` test). **Entire images** containing old-series or centavo coins were removed (rather than deleting only their label lines) so excluded coins would not sit unlabeled as background.
- **Custom Dataset (`own_v2`):** **217 own iPhone photographs** captured across `10+` surfaces and multiple camera angles covering **Normal**, **Overlap**, **Low-Light**, and **Overlap + Low-Light**—plus **23 coin-free hard-negative background photos** (e.g., polka-dot fabrics, textured tables) added strictly to `train/` to eliminate false positives.
- **Classes (4):** `0: 1_peso` (₱1), `1: 5_peso` (₱5), `2: 10_peso` (₱10), `3: 20_peso` (₱20). Old-series coins and centavos are excluded because of opposite colors (e.g., old two-tone ₱10 vs. new ₱20), phase-out status, and near-zero dataset samples.
- **Leak-Free Split (`582` images, `3,055` labeled coins):**

| Split | Public Images | Own Images | Total Images | Labeled Coins | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Train** | 258 | 156 *(incl. 23 empty BG)* | **414** | 2,036 | Near-identical `.rf.` variants grouped |
| **Validation** | 53 | 31 *(manually refined)* | **84** | 558 | Preserved cleanly for early stopping & tuning |
| **Test** | 54 | 30 *(manually refined)* | **84** | 461 | `55` Normal, `17` Overlap, `3` Low Light, `9` Both |

![Class Distribution](images/class_distribution.png)

### Architecture & Preprocessing
Both **YOLOv8n** (`3.14M` params, `6.2 MB`, CSPDarknet-inspired backbone with C2f blocks) and **YOLO11n** (`2.61M` params, `5.3 MB`, enhanced C3k2 + C2PSA spatial attention blocks) use anchor-free decoupled detection heads. Images are resized to `640×640` with targeted native YOLO augmentations—no extra offline Roboflow augmentations were applied.

| Parameter | Value | Purpose |
| :--- | :--- | :--- |
| Input Size (`imgsz`) | `640 × 640` | Balance speed and fine coin relief detail |
| Optimizer | `AdamW` | Stable convergence on small custom dataset |
| Learning Rate (`lr0` / `lrf`) | `1e-3` / `0.01` (cosine) | Smooth learning rate decay |
| Batch Size | `16` | Fits cleanly on Google Colab T4 GPU (16 GB VRAM) |
| Epochs / Patience | `80` / `20` | Early stopping if validation mAP stalls |
| Brightness Jitter (`hsv_v`) | `0.50` | Simulates dark & bright lighting conditions |
| Overlap Augmentations | `mosaic=1.0`, `mixup=0.15` | Simulates dense overlapping coin piles |
| Geometry Augmentations | `degrees=45.0`, `fliplr=0.5`, `flipud=0.5` | Coins are rotation-invariant |
| Random Seed | `42` (`deterministic=True`) | Fair, reproducible comparison |
| Tuned Inference Cutoffs | `conf=0.35`, `iou=0.45` | Tuned on validation set for value counting |

### Training Code Snippet
```python
from ultralytics import YOLO

TRAIN_CFG = dict(
    data=str(DATASET_YAML),
    imgsz=640,
    epochs=80,
    batch=16,
    patience=20,
    optimizer="AdamW",
    lr0=1e-3,
    lrf=0.01,
    cos_lr=True,
    hsv_v=0.50,
    degrees=45.0,
    fliplr=0.50,
    flipud=0.50,
    mosaic=1.0,
    mixup=0.15,
    seed=42,
    deterministic=True,
)

model = YOLO("yolov8n.pt")  # Also run with "yolo11n.pt"
model.train(name="yolov8n_coins", **TRAIN_CFG)
```

---

## Experiments & Results

### Training Progression
`YOLO11n` reached its peak validation score near epoch `38` (`~0.61` mAP@0.5) and triggered early stopping (`patience=20`) around epoch `58`, whereas `YOLOv8n` completed all `80` epochs. Both training and validation losses fell smoothly together to `~3.2`, confirming steady learning without severe overfitting.

![Loss Curve](images/loss_curve.png)
![mAP Curve](images/map_curve.png)

### Overall Test Set Metrics (`84` Images, `conf=0.35`, `iou=0.45`)

| Model | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 | Exact Value Acc | Exact Count Acc | MAE (₱) | RMSE (₱) | GPU Speed | Weight Size |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **YOLOv8n (Final `v2`)** | **0.537** | 0.687 | **62.1%** | **46.4%** | **29.8%** | 44.0% | **₱18.42** | **₱27.34** | 8.7 ms (114.3 FPS) | 6.2 MB |
| **YOLO11n (Final `v2`)** | 0.455 | **0.727** | 61.7% | 45.2% | 26.2% | **46.4%** | ₱18.58 | ₱27.97 | **6.1 ms (164.0 FPS)** | **5.3 MB** |

> *Iteration progress:* Earlier `v1` testing (before manually refining `val`/`test` labels and adding `23` coin-free background images) scored **9.4%** (`YOLOv8n`) and **5.9%** (`YOLO11n`) Exact Value Accuracy. The `v2` refinements produced more than a **3× improvement** (`9.4% → 29.8%`). *(For reference, the initial public-only baseline scored `76.4%` mAP@0.5 on simpler clean public coins.)*

**Per-Class Test AP@0.5 (`YOLOv8n` / `YOLO11n`):**
- **₱20 (`20_peso`):** **`98.3%`** / `94.0%`
- **₱1 (`1_peso`):** `56.7%` / **`58.5%`**
- **₱5 (`5_peso`):** **`47.8%`** / `43.9%`
- **₱10 (`10_peso`):** `45.6%` / **`50.4%`**

![Model Comparison](images/model_comparison.png)
![Confusion Matrices](images/confusion_matrices.png)

### Overlap & Low-Light Condition Breakdown (`YOLOv8n`, `84` Test Images)

| Condition | Test Images | Precision | Recall | mAP@0.5 | Exact Value Acc | MAE (₱) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Normal (clear)** | 55 | **0.701** | 0.690 | **77.3%** | **45.5%** | **₱8.40** |
| **Overlap Only** | 17 | 0.495 | 0.748 | 56.7% | 0.0% | ₱40.47 |
| **Low Light Only** | 3 | 0.475 | **0.763** | 59.8% | 0.0% | ₱17.33 |
| **Overlap + Low Light** | 9 | 0.453 | 0.757 | 57.0% | 0.0% | ₱38.33 |

### Controlled Low-Light Stress Test (Gamma Darkening `1.0 → 3.0`)
Darkening all `84` test images progressively (`Mean V: 128.4 → 59.4`) caused gradual degradation rather than sudden failure:
- **YOLOv8n:** `mAP@0.5` dropped from `0.621` (`Gamma 1.0`) → `0.565` (`Gamma 2.0`) → `0.470` (`Gamma 3.0`); Exact Value stayed `28.6% → 27.4%` (`MAE: ₱18.63 → ₱27.24`).
- **YOLO11n:** `mAP@0.5` dropped from `0.618` (`Gamma 1.0`) → `0.545` (`Gamma 2.0`) → `0.446` (`Gamma 3.0`); Exact Value `26.2% → 21.4%` (`MAE: ₱18.25 → ₱27.93`).

![Condition Breakdown](images/condition_breakdown.png)
![Low-Light Stress Test](images/lowlight_stress_test.png)
![Value Counting Samples](images/value_counting_samples.png)

### Demo & Presentation
- **Presentation Slides (Google Slides):** [CSC173 Coin Detection - Presentation](https://docs.google.com/presentation/d/1-jqSTwAv19Mg5vI7xkS7a8md8bca9AJenOwrL6A7lVE/edit) *(also exported locally at `presentation/deck.pptx`)*
- **Interactive App:** `app.py` (Gradio web app with **Photo Upload / Snapshot** and **Live Webcam / Mobile Stream**, model switcher, and live **Confidence** / **NMS IoU** sliders)
- **Final Presentation + Demo Video:** [CSC173_Monsanto_Final.mp4](demo/CSC173_Monsanto_Final.mp4) | [Google Drive Mirror](https://drive.google.com/file/d/1mCqHX6dpdKDeXQ3SQqBg7FgfygADUJPA/view) *(26m 48s, 720p — Slides 1–10 → Photo Upload Demo → Mobile Live Camera Demo → Slides 11–12 Q&A; original standalone demo video preserved)*

#### Interactive Demo Slider Parameters
| Parameter | Default | Purpose | Lower Value Effect | Higher Value Effect |
| :--- | :---: | :--- | :--- | :--- |
| **Confidence Threshold** (`0.10 – 0.90`) | `0.35` *(Upload)* / `0.40` *(Live)* | Minimum certainty required before displaying a coin bounding box and adding its peso value. | `~0.15 – 0.25` reveals fainter silver **₱5** and **₱10** coins in low light or busy backgrounds, at the risk of extra false positives. | `0.50+` filters out false alarms on patterned surfaces/tables, but may drop uncertain silver coins. |
| **NMS IoU Threshold** (`0.20 – 0.90`) | `0.45` | Controls **Non-Maximum Suppression (NMS)** duplicate removal based on **Intersection over Union (IoU)** overlap between predicted boxes. | `~0.20 – 0.30` aggressively merges nearby boxes—useful for spread-out coins, but can accidentally erase adjacent coins in a pile. | `0.65 – 0.75` keeps legitimate **overlapping coins** in dense piles without suppressing neighbors (going too high, `0.85+`, may leave duplicate boxes on one coin). |
---

## Discussion
- **Strengths:**
  - Bi-metallic **₱20** achieves **`98%`** confusion-matrix accuracy on both models and **`98.3%` AP@0.5** on `YOLOv8n`.
  - Both models run well above real-time (`114–164 FPS` on T4 GPU) with lightweight `5–6 MB` weights suitable for mobile and web streaming.
  - Fixing the Gradio **RGB → BGR** channel mismatch (`cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)`) before Ultralytics inference restored true brass/gold color recognition during live demos.
- **Limitations:**
  - **Silver Coin Confusion & Label Skew:** `₱1`, `₱5`, and `₱10` share nickel-plated silver surfaces, and `own/train` (`133` coin images) retained residual auto-label skew (`504` `1_peso` boxes vs. `225` `5_peso` and `196` `10_peso`), causing `58%` of true `₱5` and `₱10` coins to be predicted as `₱1` in `YOLOv8n`.
  - **Strict All-or-Nothing Value Metric:** Missing or misclassifying even **one** coin in a 10-coin pile marks the entire frame `0%` exact—explaining why Overlap/Low-Light show `0%` Exact Value despite maintaining **`74.8%–76.3%` Recall**.
  - **Complete Occlusion:** A single 2D RGB camera cannot observe coins 100% buried beneath vertical stacks.
- **Key Insights:**
  - Adding **23 coin-free hard-negative background photos** strictly to `train/` dramatically cut false detections on patterned fabrics (such as polka dots), and refining `val`/`test` labels gave an honest evaluation that tripled Exact Value Accuracy (`9.4% → 29.8%`).
  - **Precision matters more than Recall for peso counting:** Although `YOLO11n` runs faster and detects slightly more coins (`72.7%` Recall), its lower Precision (`0.455`) adds phantom pesos; `YOLOv8n` (`0.537` Precision) produces cleaner total peso sums.

---

## Ethical Considerations
- **Dataset & Class Bias:** The training set contains substantially more `1_peso` annotations than `5_peso` and `10_peso`, which biases uncertain predictions toward under-counting high-value silver coins (`₱5`/`₱10` misread as `₱1`). In addition, old-series coins, centavos, and foreign currencies are excluded.
- **Financial Reliability & Misuse:** Because the system cannot reliably count completely buried coins or guarantee 100% exact totals in dim/crowded piles, it should **not** be deployed as an unattended payment-verification system (e.g., vending machines or POS registers without human confirmation). It is intended strictly as a counting aid.
- **Privacy:** All dataset images contain only inanimate coins and everyday flat surfaces (tables, fabrics, notebooks); **no human faces, personal identities, or biometric data** are included in training or evaluation.
- **Transparency:** All limitations, class imbalances, and failure cases are openly reported alongside raw CSV benchmarks in `results/`.

---

## Conclusion
This project successfully delivered an end-to-end Philippine Peso coin detection and value-counting system comparing **YOLOv8n** and **YOLO11n** on a custom-augmented, leak-free **582-image dataset** covering overlap and low-light challenges. `YOLOv8n` proved best overall for accurate peso totals (`62.1%` mAP@0.5, `29.8%` Exact Value Accuracy overall, `45.5%` on Normal scenes, `₱8.40` Normal MAE, and `98.3%` AP@0.5 on ₱20), while `YOLO11n` offered faster inference (`164.0 FPS`) and smaller size (`5.3 MB`).

**Future Directions:**
1. **Manual Cleanup of `own/train` Labels:** Relabel the remaining `133` training coin photos in Roboflow to eliminate the `1_peso` auto-label bias on `₱5` and `₱10` coins, plus train at higher resolution (`imgsz=800–960`) to preserve small embossed numerals.
2. **Low-Light Pre-Enhancement:** Apply lightweight CLAHE (Contrast Limited Adaptive Histogram Equalization) prior to inference for dim environments.
3. **Offline Mobile Deployment:** Export weights to **ONNX / TFLite** with multi-frame temporal smoothing for an offline Android/iOS coin-counting app, and incorporate optional millimeter-scale reference estimation to separate silver diameters.

---

## Installation

### Option A — Run Locally (Gradio Demo)
1. Clone the repository:
   ```bash
   git clone https://github.com/AndoreiSuk/CSC173-Monsanto.git
   cd CSC173-Monsanto/final-project
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Place your trained weights inside `./weights/` (`yolov8n_best.pt` and `yolo11n_best.pt`, saved under `My Drive/coin_project/runs/` after running the Colab notebook).
4. Launch the web & mobile demo:
   ```bash
   python app.py
   ```

### Option B — Run in Google Colab (Training + Live Demo)
Open `CSC173_Peso_Coin_Detection.ipynb` in Google Colab, select **Runtime → Change runtime type → T4 GPU**, mount Google Drive with `My Drive/coin_project/`, and run **all cells** (or set `LAUNCH_DEMO = True` in **Section 9** to generate a public HTTPS `*.gradio.live` link for laptop and phone cameras).

**`requirements.txt`:**
```text
ultralytics>=8.3.0
gradio>=4.40.0
opencv-python-headless>=4.10.0
numpy>=1.26.0
pandas>=2.2.0
matplotlib>=3.9.0
seaborn>=0.13.0
pyyaml>=6.0.1
scikit-learn>=1.5.0
Pillow>=10.4.0
```

---

## References
[1] Jocher, G., Chaurasia, A., & Qiu, J. (2023). *Ultralytics YOLOv8 / YOLO11*. Ultralytics. https://github.com/ultralytics/ultralytics  
[2] Lin, T.-Y., Maire, M., Belongie, S., et al. (2014). *Microsoft COCO: Common Objects in Context*. ECCV.  
[3] Deng, J., Dong, W., Socher, R., et al. (2009). *ImageNet: A Large-Scale Hierarchical Image Database*. CVPR.  
[4] `yolo-ocqoo` (2024). *coin-detection-6ybsj Dataset*. Roboflow Universe. https://universe.roboflow.com/yolo-ocqoo/coin-detection-6ybsj  
[5] Bangko Sentral ng Pilipinas (BSP). *New Generation Currency (NGC) Coin Series*. https://www.bsp.gov.ph  

---

## GitHub Pages
View this project site: [[https://andoreisuk.github.io/CSC173-Monsanto/final-project/](https://andoreisuk.github.io/CSC173-Monsanto/final-project/)](https://github.com/AndoreiSuk/CSC173-Monsanto/tree/main/final-project)
