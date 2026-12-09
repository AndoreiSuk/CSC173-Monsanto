# Deep Computer Vision Project Proposal

**Student:** Andrey Gwynn N. Monsanto, 2021-2028
**Date:** Dec 5, 2026

## 1. Project Title

Deep Learning-Based Detection and Value Counting of Philippine Peso Coins Under Overlap and Low Light

## 2. Problem Statement

Coins are used daily in the Philippines, for example in jeepney fares and small store purchases. Counting mixed coins by hand takes time and can lead to mistakes. This project develops a computer vision system that detects New Generation Currency ₱1, ₱5, ₱10 and ₱20 coins in a photo and computes their total value. It will also examine how overlapping coins and low light affect detection. Old-series and centavo coins are excluded.

## 3. Objectives

- Develop and train a deep computer vision model that detects the four peso coins, targeting at least 0.85 mAP@0.5 on the test set.
- Implement a complete training pipeline covering data preprocessing, model training, validation and evaluation.
- Compare two YOLO models on precision, recall, mAP and inference speed.
- Compute the total value of detected coins and measure how often it is correct.
- Test performance under low light and with overlapping coins.

## 4. Dataset Plan

- **Source:** my own coin photos (target: 200), supplemented by the [coin detection dataset](https://universe.roboflow.com/yolo-ocqoo/coin-detection-6ybsj) on Roboflow Universe (800 images before filtering, CC BY 4.0).
- **Classes:** ₱1, ₱5, ₱10 and ₱20.
- **Acquisition:** photograph both sides of the coins on varied backgrounds, angles and lighting. Download the public dataset, remove images containing old-series or centavo coins, check its labels and label my own photos.
- **Split:** 70% training, 15% validation, 15% testing. Near-identical photos stay in one set. Final testing uses my own photos.

## 5. Technical Approach

**Architecture sketch**

```text
Input photo, resized to 640 x 640
                |
                v
Backbone: extracts visual features
                |
                v
Neck: combines features across scales
                |
                v
Head: predicts boxes and classes
                |
                v
Coins labeled, then values added up
```

- **Model:** YOLOv8n and YOLO11n, both pretrained and fine-tuned on the coin data.
- **Framework:** PyTorch with the Ultralytics library.
- **Hardware:** Google Colab GPU.

## 6. Expected Challenges & Mitigations

| Challenge | Solution |
| --- | --- |
| Small dataset | Augmentation (rotation, brightness, scale) and transfer learning |
| Coins look similar in color and size | Include close and far shots of every coin and review confused classes |
| Glare and low light | Collect photos in varied lighting and adjust brightness during training |
| Overlapping coins | Include piles and partly hidden coins, and label each visible coin |
| Uneven number of images per coin | Check class counts and photograph more of the coins with fewer examples |
