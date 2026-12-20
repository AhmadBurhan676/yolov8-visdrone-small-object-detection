=====================================================================
AI 375 Computer Vision - Assignment 2
Small Object Detection Using YOLOv8: Baseline vs. Fine-Tuned Model
=====================================================================
Student name : <YOUR NAME>
Roll number  : <YOUR ID>
Semester     : <SEMESTER>
GitHub repo  : <YOUR GITHUB REPOSITORY LINK>

---------------------------------------------------------------------
1. PROJECT SUMMARY
---------------------------------------------------------------------
This project compares a pretrained YOLOv8 model (baseline, no fine-tuning)
with the same architecture fine-tuned on the VisDrone-DET dataset for
small-object detection in aerial images. Both models use the same
architecture and image resolution and are evaluated on exactly the same
test images.

  Architecture      : <yolov8n.pt | yolov8s.pt>
  Image size        : <IMGSZ> x <IMGSZ> (identical for training and both evaluations)

---------------------------------------------------------------------
2. REPOSITORY CONTENTS
---------------------------------------------------------------------
  YOLOv8_VisDrone_Assignment2.ipynb  Full notebook (all outputs retained)
  demo_realtime.py                   Real-time webcam/video demo script
  best.pt                            Fine-tuned weights (best validation fitness)
                                     <or: download link if file > 100 MB: ____>
  training_config.json               Hyper-parameters passed to model.train()
  training_config_args.yaml          Full Ultralytics args.yaml of the run
  training_log_results.csv           Per-epoch losses/metrics (train + val)
  comparison_table.csv               Baseline vs fine-tuned, 6 metrics
  per_class_ap50.csv                 Per-class AP@0.5 on the test split
  analysis_*.csv                     Size / false-positive / crowd analysis
  *.png                              Loss curves, comparison chart, sample detections
  visdrone_yolo.yaml                 Dataset config used for training/evaluation
  requirements_frozen.txt            Exact package versions of my run
  demo_video.<mp4>                   15-20 s real-time detection recording
  Technical_Report.pdf               4-6 page report

---------------------------------------------------------------------
3. DATASET DETAILS
---------------------------------------------------------------------
Dataset   : VisDrone2019-DET (aerial images from drones; small, crowded,
            partially occluded objects)
Source    : <official GitHub / Ultralytics mirror of the official archives / Kaggle banuprasadb/visdrone-dataset>
            https://github.com/VisDrone/VisDrone-Dataset
            https://www.kaggle.com/datasets/banuprasadb/visdrone-dataset
Classes   : 10 -> pedestrian, people, bicycle, car, van, truck, tricycle,
            awning-tricycle, bus, motor

Splits used (copy the exact numbers printed by the notebook, Section 1):
  Train : <N_TRAIN> images (<N_TRAIN_BOXES> boxes)   VisDrone2019-DET-train   [subset used? <No / Yes: ____ images, seed 42>]
  Val   : <N_VAL> images (<N_VAL_BOXES> boxes)       VisDrone2019-DET-val
  Test  : <N_TEST> images (<N_TEST_BOXES> boxes)     VisDrone2019-DET-test-dev (labelled test split)

Data-leakage policy:
  - train split  -> weight updates only
  - val split    -> monitoring during training and best.pt selection
  - test split   -> final evaluation of baseline and fine-tuned models only
  - The notebook asserts that the three image sets are disjoint.

---------------------------------------------------------------------
4. PREPROCESSING STEPS
---------------------------------------------------------------------
1. Download VisDrone2019-DET train / val / test-dev archives.
2. Convert annotations (bbox_left, bbox_top, bbox_width, bbox_height, score,
   category, truncation, occlusion) to YOLO format
   "class cx cy w h" (normalised to [0,1], boxes clipped to the image).
3. Class ids 1..10 -> 0..9. Ignored regions (score = 0, category 0) and the
   "others" category (11) are removed.
4. Create visdrone_yolo.yaml with train / val / test paths and class names.
5. Baseline class mapping: the pretrained COCO model (80 classes) is converted
   to 10 outputs by selecting the corresponding COCO class channels
   (pedestrian/people->person, bicycle->bicycle, car/van->car, truck->truck,
   bus->bus, motor/tricycle/awning-tricycle->motorcycle). No weights are trained
   or modified besides this re-indexing.
6. Training augmentation: Ultralytics defaults (mosaic, HSV, flip, scale).
   <edit if you changed anything>

---------------------------------------------------------------------
5. EXECUTION ENVIRONMENT  (fill from the notebook's environment printout / run_summary.json)
---------------------------------------------------------------------
  OS / platform   : <e.g. Google Colab, Ubuntu 22.04>
  Python          : <version>
  GPU             : <e.g. Tesla T4 16 GB> | CUDA <version>
  PyTorch         : <version>
  Ultralytics     : <version>
  Training time   : <minutes>

---------------------------------------------------------------------
6. REQUIRED LIBRARIES
---------------------------------------------------------------------
  ultralytics, torch, torchvision, numpy, pandas, matplotlib, opencv-python,
  pyyaml, pillow, tqdm, tabulate
  Install:  pip install -U ultralytics tabulate
  Exact versions used: see requirements_frozen.txt

---------------------------------------------------------------------
7. RANDOM SEED
---------------------------------------------------------------------
  SEED = 42, applied to python `random`, numpy, torch (CPU+CUDA),
  cuDNN deterministic mode, PYTHONHASHSEED, and `seed=42, deterministic=True`
  in Ultralytics training. The sample images and the speed-benchmark images are
  drawn with the same seed. (GPU kernels can still cause small run-to-run
  differences.)

---------------------------------------------------------------------
8. TRAINING PARAMETERS  (copy from training_config.json)
---------------------------------------------------------------------
  Epochs            : <EPOCHS>   (early-stopping patience <PATIENCE>)
  Batch size        : <BATCH>
  Image resolution  : <IMGSZ>
  Optimizer         : <AdamW>
  Initial LR (lr0)  : <0.001>      Final LR factor (lrf): <0.01>
  Pretrained weights: <yolov8n.pt>
  best.pt selection : highest validation fitness (0.1*mAP50 + 0.9*mAP50-95) on the VAL split

---------------------------------------------------------------------
9. HOW TO REPRODUCE THE RESULTS
---------------------------------------------------------------------
A. Notebook (recommended, Google Colab or any machine with an NVIDIA GPU)
   1. Clone the repository:
        git clone <YOUR REPO LINK>
        cd <repo>
   2. Open YOLOv8_VisDrone_Assignment2.ipynb (Colab: Runtime > Change runtime type > GPU).
   3. Run all cells in order (Runtime > Run all). The notebook will:
        - install dependencies, fix the seed, report the GPU
        - download VisDrone-DET and convert annotations to YOLO format
        - print the exact train/val/test sizes
        - evaluate the baseline on the test split           (Task 1)
        - fine-tune on train, validate on val               (Task 2)
        - evaluate best.pt on the same test split           (Task 3)
        - create the comparison table, loss curves, bar chart, sample detections
        - run the size / false-positive / crowd analysis
        - copy deliverables to submission/
   4. All outputs are written to runs_assignment2/ and submission/.
   Configuration (architecture, image size, epochs, batch size, ...) is at the
   top of the notebook ("CONFIG" cell). Do not change ARCH or IMGSZ between baseline and
   fine-tuned runs.

B. Evaluate only (skip training): place best.pt in the repo folder, run the
   dataset-preparation cells (Section 1) and the evaluation cells (Sections 2 and 4).

C. Real-time demo
        pip install ultralytics opencv-python
        python demo_realtime.py --weights best.pt --source 0                 # webcam
        python demo_realtime.py --weights best.pt --source clip.mp4 --save out.mp4
   Press 'q' or ESC to quit. The window shows boxes, class labels,
   confidence scores and live FPS.

---------------------------------------------------------------------
10. FINAL RESULTS (paste from the notebook - do not edit numbers by hand)
---------------------------------------------------------------------
| Metric               | Baseline | Fine-Tuned |
|----------------------|----------|------------|
| Precision            | <   >    | <   >      |
| Recall               | <   >    | <   >      |
| mAP@0.5              | <   >    | <   >      |
| mAP@0.5:0.95         | <   >    | <   >      |
| Inference time (ms)  | <   >    | <   >      |
| FPS                  | <   >    | <   >      |

Definitions: Precision/Recall/mAP from Ultralytics val() on the test split
(conf=0.001, NMS IoU=0.6). Inference time = mean total per-image latency
(pre-process + model + NMS) at batch size 1 over <BENCH_N> test images;
FPS = 1000 / inference time.

---------------------------------------------------------------------
11. KNOWN LIMITATIONS / NOTES
---------------------------------------------------------------------
  - Baseline uses a COCO->VisDrone class mapping (see Section 4, item 5).
  - Tricycle / awning-tricycle have no COCO equivalent (proxy: motorcycle).
  - <Add anything specific to your run: subset used, reduced epochs, hardware.>
