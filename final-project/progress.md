# CSC173 Deep Computer Vision Project Progress Report
**Student:** Andrey Gwynn N. Monsanto, 2021-2028  
**Date:** December 14, 2026  
**Repository:** https://github.com/yourusername/CSC173-DeepCV-Monsanto  

## 📊 Current Status
| Milestone | Status | Notes |
|-----------|--------|-------|
| Dataset Preparation | ✅ Completed (Public) / 🔄 In Progress (Own) | 365 cleaned NGC coin images from Roboflow (`255/55/55`); 57/200 own photos captured (`39` normal, `18` overlap) |
| Initial Training | ✅ Completed | YOLOv8n (`50` epochs) & YOLO11n (`50` epochs) trained on Colab T4 GPU |
| Baseline Evaluation | ✅ Completed | YOLOv8n (`76.4%` Test mAP@0.5) vs. YOLO11n (`74.5%` Test mAP@0.5, `56.4%` Exact Value Accuracy) |
| Model Fine-tuning | ⏳ In Progress | Confidence/IoU threshold sweep done (`conf=0.55`, `iou=0.75`); adding own 200 photos next to reach `>=85%` mAP@0.5 |

## 1. Dataset Progress
- **Public dataset (cleaned):** **365 images** retained out of 800+ raw Roboflow images (`coin-detection-6ybsj`) after removing every image containing old-series or centavo coins.
- **Train/Val/Test split:** **255 / 55 / 55** (`69.9% / 15.1% / 15.1%`) with leak-free grouping (near-identical Roboflow `.rf.` variants & dHash clusters kept in the same split).
- **Own photo acquisition (in progress):** **57 / 200** photos captured (`39` `normal`, `18` `overlap` across varied indoor surfaces & 3 camera angles per set); `lowlight` and `overlap_lowlight` sets pending capture and labeling.
- **Classes implemented:** 4 New Generation Currency (NGC) classes: `1_peso` (₱1), `5_peso` (₱5), `10_peso` (₱10), `20_peso` (₱20).
- **Preprocessing applied:** Resize (`640×640`), label remapping, leak-free split, and training augmentations (rotation `±45°`, horizontal/vertical flip, scale `0.5`, brightness jitter `hsv_v=0.5`, mosaic, mixup).

**Sample data preview:**
![Dataset Sample](images/dataset_sample.png)

## 2. Training Progress

**Training Curves (so far)**
![Loss Curve](images/loss_curve.png)
![mAP Curve](images/map_curve.png)

**Current Metrics (YOLOv8n — Best Epoch 48):**
| Metric | Train | Val | Test |
|--------|-------|-----|------|
| Total Loss | 2.667 | 3.089 | — |
| mAP@0.5 | — | 77.4% | 76.4% |
| Precision | — | 0.714 | 0.739 |
| Recall | — | 0.748 | 0.754 |

**Baseline Model Comparison (Test Set, 55 images):**
| Model | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 | Exact Value Acc | MAE (₱) | Speed |
|-------|-----------|--------|---------|--------------|-----------------|---------|-------|
| **YOLOv8n** | **0.739** | **0.754** | **76.4%** | 55.3% | 47.3% | **₱5.91** | 7.7 ms (130.2 FPS) |
| **YOLO11n** | 0.713 | 0.723 | 74.5% | **59.9%** | **56.4%** | ₱6.18 | **6.8 ms (146.9 FPS)** |

*Per-class Test AP@0.5 (YOLOv8n / YOLO11n):* ₱1 (`88.8%` / `87.2%`), ₱5 (`45.9%` / `40.6%`), ₱10 (`72.3%` / `75.0%`), ₱20 (`98.4%` / `95.3%`).

**Model Comparison & Low-Light Stress Test:**
![Model Comparison](images/model_comparison.png)
![Low-Light Stress Test](images/lowlight_stress_test.png)

## 3. Challenges Encountered & Solutions
| Issue | Status | Resolution |
|-------|--------|------------|
| Old-series & centavo coins in public dataset | ✅ Fixed | Filtered out 435+ images containing excluded/centavo labels so only clean NGC ₱1/₱5/₱10/₱20 remain |
| Silver coin confusion (`₱5` AP@0.5 = `45.9%` vs. `₱20` = `98.4%`) | ⏳ Ongoing | Collecting 200 balanced own photos with mixed heads/tails & side-by-side silver coins (`₱1`, `₱5`, `₱10`) |
| NMS suppressing overlapping coins during value counting | ✅ Improved | Tuned `conf=0.55` and raised NMS `iou=0.75` on validation set |
| Low-light accuracy drop (`76.5%` → `69.3%` mAP@0.5 at `gamma=3.0`) | ⏳ Ongoing | Added `hsv_v=0.5` brightness jitter; capturing real `lowlight` & `overlap_lowlight` own photos next |

## 4. Next Steps (Before Final Submission)
- [ ] Capture remaining own photos (`21` normal, `42` overlap, `40` low-light, `40` overlap + low-light) to complete the 200-image set
- [ ] Auto-label & manually verify all 200 own photos in YOLO format (`own_photos/`)
- [ ] Re-train YOLOv8n & YOLO11n on combined dataset (aiming for `≥ 85%` Test mAP@0.5 and higher ₱5/₱10 AP)
- [ ] Run final evaluation on real overlapping and low-light test photos
- [ ] Record 5-min demo video using the Gradio coin counter app and finalize `README.md`
