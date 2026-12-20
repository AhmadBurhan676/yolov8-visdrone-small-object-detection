# Technical Report Outline (4–6 pages)

**Title:** Small Object Detection with YOLOv8 on VisDrone: Baseline vs. Fine-Tuned Model
**Student:** `<NAME, ID>` | **Course:** AI 375 Computer Vision | **GitHub:** `<REPO LINK>`

> Placeholders look like `[PASTE: …]`. Every number must come from your notebook output. Where a sentence depends on
> your results, the outline gives you an **"If … then …"** guide, not a conclusion. Pick the branch that matches *your* data.

Suggested page budget: Intro 0.5 · Methodology 1.5 · Results 1.5–2 · Analysis 1.5 · Conclusion 0.5 (+ figures inline).

---

## 1. Introduction (≈ ½ page)
- Problem: detecting small, crowded, partially occluded objects in drone imagery.
- Why it is hard: few pixels per object, scale variation, clutter, occlusion, class imbalance, downscaling to the network input size.
- Objective: test experimentally whether fine-tuning YOLOv8 on VisDrone improves detection versus the pretrained (COCO) model.
- One-sentence summary of what you did and the headline outcome `[PASTE: one-line result after you have it]`.

## 2. Methodology (≈ 1.5 pages)

### 2.1 Dataset
- VisDrone2019-DET: aerial images, 10 classes (list them), source: `[PASTE: GitHub / Kaggle / mirror]`.
- Annotation conversion to YOLO format; ignored regions and "others" removed.
- **Split table** (exact from notebook Section 1):

| Split | Folder | Images | Boxes |
|---|---|---|---|
| Train | `[PASTE]` | `[PASTE]` | `[PASTE]` |
| Val | `[PASTE]` | `[PASTE]` | `[PASTE]` |
| Test | VisDrone2019-DET-test-dev | `[PASTE]` | `[PASTE]` |

- Subset used? `[PASTE: full / N images, seed 42]`
- Object-size distribution `[OPTIONAL: PASTE size_tbl "# GT objects" column]` — supports the "mostly small objects" claim.
- Leakage control: disjoint splits (assert in notebook), test never used for training or model selection.

### 2.2 Models
- Architecture `[yolov8n/yolov8s]`, input size `[IMGSZ]` — identical for both models (fair comparison).
- **Baseline:** pretrained COCO weights, no fine-tuning. Explain the COCO→VisDrone class mapping and why it is necessary (80 vs 10 classes, mismatched indices); give the mapping table and flag the assumptions (van→car, tricycle→motorcycle, pedestrian & people share *person*).
- **Fine-tuned:** same weights as initialisation, trained on the train split.

### 2.3 Training setup (table)
| Parameter | Value |
|---|---|
| Epochs (planned / actually run if early-stopped) | `[PASTE]` |
| Batch size | `[PASTE]` |
| Image size | `[PASTE]` |
| Optimizer | `[PASTE]` |
| Initial LR / final LR factor | `[PASTE]` |
| Augmentation | Ultralytics defaults (`[edit if changed]`) |
| Seed | 42 |
| Hardware / training time | `[PASTE: GPU, minutes]` |
| best.pt selection | highest val fitness (0.1·mAP50 + 0.9·mAP50-95) on **val** |

### 2.4 Evaluation protocol
- Both models evaluated on the **same** test images with the same settings (`conf=0.001`, NMS IoU 0.6, `imgsz=[PASTE]`).
- Metrics: Precision, Recall (Ultralytics: mean over classes at best-F1 confidence), mAP@0.5, mAP@0.5:0.95.
- Speed: batch size 1, `[BENCH_N]` test images, warm-up excluded; inference time = pre + model + NMS; FPS = 1000/ms. State the hardware.
- Extra analysis (fixed conf = 0.25, IoU ≥ 0.5 matching): recall by object size (COCO thresholds on original pixels), false positives, scene density terciles.

## 3. Experimental Results (≈ 1.5–2 pages)

### 3.1 Main comparison table (Task 3)
`[PASTE: comp table from notebook Section 4 — all 6 metrics, plus absolute / relative change]`

### 3.2 Training behaviour
- `[INSERT FIGURE: loss_curves.png]` — box / cls / dfl, train vs. val.
- Describe: do val losses plateau or rise (over-fitting)? On which epoch was best.pt selected? Did early stopping trigger? `[PASTE]`
- Optional: `[INSERT FIGURE: val_metrics_curves.png]`.

### 3.3 Performance graph
`[INSERT FIGURE: comparison_chart.png]`

### 3.4 Per-class results
`[PASTE: per_class_ap50 table]` — which classes gain most/least? Relate to class frequency and object size (e.g., rare classes such as awning-tricycle).

### 3.5 Qualitative results
`[INSERT FIGURES: sample_<image>.png × 5 (GT | Baseline | Fine-tuned)]`
`[PASTE: sample_confidence_comparison table]`
- Describe 2–3 concrete observations per figure: missed objects, extra boxes, wrong class, confidence differences.

### 3.6 Real-time demo
- One paragraph + `[PASTE: FPS observed in the demo and hardware]`; mention the video file name and what it shows.

## 4. Performance Analysis (≈ 1.5 pages) — answer each question explicitly, with evidence

**Q1. Did fine-tuning improve small-object detection?**
- Evidence: mAP@0.5 / mAP@0.5:0.95 change `[PASTE]`; recall by size table (small bucket) `[PASTE]`.
- If small-object recall and mAP increased → state by how much, and relate to the baseline's COCO training (few tiny, aerial-view objects, different viewpoint/domain).
- If gains were small → discuss capacity of the nano model, the 640 px downscale (a 32 px object in a ~2000 px image becomes ~10 px), and anchor-free stride limits (smallest stride 8).
- Compare with medium/large objects: is the gain concentrated in small objects?

**Q2. Which model has better precision and recall?**
- Quote both values `[PASTE]`, plus the fixed-threshold P/R/F1 table `[PASTE]`.
- Interpretation guide: if recall rose a lot but precision rose less or fell → the fine-tuned model finds more objects at the cost of extra boxes; if both rose → it learned the domain better.
- Caveat for the baseline: pedestrian/people share a COCO source channel, which lowers precision for the baseline by construction.

**Q3. Does fine-tuning introduce false positives?**
- Evidence: FP count and FP/image `[PASTE fp_tbl]`; examples from sample figures.
- Typical sources to check in your images: detections in VisDrone *ignored regions* (not in GT, counted as FP), duplicates, pedestrian↔people confusion, car↔van, tricycle variants, background clutter (poles, shadows).
- Report honestly whichever direction your numbers show.

**Q4. Is the fine-tuned model better on crowded scenes?**
- Evidence: density-tercile table `[PASTE crowd_tbl]` and `[INSERT FIGURE: size_and_density_analysis.png]`.
- Discuss: recall drop in high-density scenes? NMS suppressing overlapping true boxes? Occlusion? Compare the *gap* between models in low vs. high density, not just absolute values.

**Q5. What limitations remain?**
Pick those supported by your results/figures:
- Very small / distant / heavily occluded objects still missed (recall in the small bucket `[PASTE]`).
- Input downscaling to `[IMGSZ]`; tiling (SAHI), larger `imgsz`, P2 head, or a bigger model could help.
- Class confusion between visually similar classes; class imbalance (car ≫ awning-tricycle).
- Domain: drone altitude/angle/lighting variation; test-dev is from the same distribution as training.
- Baseline comparison uses a class-mapping assumption; zero-shot baseline isn't trained on these 10 classes.
- Single run/seed → no confidence intervals; limited epochs/hardware; speed measured on `[GPU]` only.
- Speed/accuracy trade-off: both models share an architecture, so latency differences should be small `[CHECK against your table]`.

## 5. Conclusions (≈ ½ page)
- Restate the main finding with 2–3 key numbers `[PASTE]`.
- Answer the objective: *does fine-tuning improve small-object detection?* (yes/no/partly, with evidence).
- Practical takeaway (e.g., deployment FPS vs. accuracy) and 2–3 concrete future-work items (larger `imgsz`, `yolov8s/m`, SAHI tiling, more epochs, class-balanced sampling, augmentation tuning).

## 6. Reproducibility & Links
- GitHub repository: `[PASTE LINK]` (notebook with outputs, README.txt, demo script, best.pt or download link, demo video).
- Seed 42; environment: `[PASTE: Python / PyTorch / Ultralytics / GPU]`.

## References (suggested)
- Du et al., *VisDrone-DET2018: The Vision Meets Drone Object Detection in Image Challenge Results*, ECCVW 2018 / Zhu et al., *Detection and Tracking Meet Drones Challenge*, TPAMI 2021.
- Jocher, Chaurasia, Qiu — *Ultralytics YOLOv8* (https://github.com/ultralytics/ultralytics).
- Lin et al., *Microsoft COCO: Common Objects in Context*, ECCV 2014.
- Verify each citation's details before including it.

---

### Writing tips
- Explain *why*, not just *what*: every number in a table should be followed by one sentence of interpretation.
- Keep figures readable (≥ 8 cm wide); caption each figure/table and refer to it in the text.
- Mention honestly anything that went wrong or was reduced (epochs, subset, hardware).
