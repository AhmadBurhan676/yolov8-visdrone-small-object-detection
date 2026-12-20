# Small Object Detection Using YOLOv8: Baseline vs Fine-Tuned Model

**Course:** AI 375 Computer Vision  
**Student:** [Name]  
**Date:** 20 December 2026  
**GitHub:** [Repository URL]

## Abstract
This experiment compares pretrained YOLOv8n with the same architecture
fine-tuned on VisDrone for small-object detection. Insert only measured
results after running the experiments.

## 1. Introduction
Small objects in aerial images are difficult to detect because they occupy
few pixels, may be crowded, and can be partially occluded. This experiment
tests whether fine-tuning improves detection.

## 2. Dataset and preprocessing
Dataset version/source: [fill in]  
Training images: [count]  
Validation images: [count]  
Test images: [count]  
Classes: pedestrian, people, bicycle, car, van, truck, tricycle,
awning-tricycle, bus, motor.

Explain annotation conversion, ignored categories, image resizing and split
creation. Confirm that test images were not used for training.

## 3. Methodology
Architecture: YOLOv8n  
Baseline: pretrained yolov8n.pt without fine-tuning.  
Fine-tuned model: same architecture trained on VisDrone training data.  
Epochs: 50; batch: 8; resolution: 640; optimizer: AdamW;
learning rate: 0.001; workers: 4; random seed: 42.

Explain the shared class mapping used to make baseline and fine-tuned
evaluation comparable. COCO and VisDrone class taxonomies differ.

## 4. Results

| Metric | Baseline | Fine-tuned |
|---|---:|---:|
| Precision | [measured] | [measured] |
| Recall | [measured] | [measured] |
| mAP@0.5 | [measured] | [measured] |
| mAP@0.5:0.95 | [measured] | [measured] |
| Inference time (ms) | [measured] | [measured] |
| FPS | [measured] | [measured] |

Add five baseline detections, the same five fine-tuned detections,
ground-truth boxes, confidence comparisons, loss curves and a metric graph.

## 5. Discussion
Answer from measured outputs:
1. Does fine-tuning improve small-object detection?
2. Which model has better precision and recall?
3. Does fine-tuning introduce false positives?
4. Does it perform better in crowded scenes?
5. What limitations remain?

Discuss missed detections, duplicate boxes, occlusion, tiny objects,
class imbalance, resolution and speed where supported by results.

## 6. Real-time demo
Describe the webcam/video source, checkpoint, confidence threshold and
observed FPS. Include the required 15-20 second recording.

## 7. Conclusion
State what the measured results demonstrate. Do not claim improvement
unless the test results support it.

## References
VisDrone Dataset: https://github.com/VisDrone/VisDrone-Dataset  
Ultralytics: https://docs.ultralytics.com/
