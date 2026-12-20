#!/usr/bin/env python3
"""
Real-time object detection demo with the fine-tuned YOLOv8 model (VisDrone).

Shows bounding boxes, class labels, confidence scores and a live FPS counter.

Examples
--------
  # live webcam (index 0), press 'q' or ESC to quit
  python demo_realtime.py --weights best.pt --source 0

  # a video file, also save the annotated output
  python demo_realtime.py --weights best.pt --source drone_clip.mp4 --save demo_output.mp4

  # larger input for tiny objects (use the SAME imgsz you trained/evaluated with if possible)
  python demo_realtime.py --weights best.pt --source 0 --imgsz 640 --conf 0.25

Tip for the assignment video (15-20 s): run this script and record your screen
(Win+G / OBS / QuickTime / Colab is NOT suitable for webcam). The recording must
show the live detection window. Point the webcam at an aerial-view video/photo
playing on a second screen if you have no drone footage -- VisDrone classes are
pedestrian, people, bicycle, car, van, truck, tricycle, awning-tricycle, bus, motor.

Requirements: pip install ultralytics opencv-python
"""
import argparse
import time
from collections import deque

import cv2
import numpy as np
from ultralytics import YOLO


def parse_args():
    p = argparse.ArgumentParser(description="Real-time YOLOv8 detection (webcam or video file)")
    p.add_argument("--weights", default="best.pt", help="path to fine-tuned weights")
    p.add_argument("--source", default="0", help="webcam index (e.g. 0) or path to a video file")
    p.add_argument("--imgsz", type=int, default=640, help="inference image size")
    p.add_argument("--conf", type=float, default=0.25, help="confidence threshold")
    p.add_argument("--iou", type=float, default=0.7, help="NMS IoU threshold")
    p.add_argument("--device", default=None, help="'cpu', '0', ... (default: auto)")
    p.add_argument("--half", action="store_true", help="FP16 inference (GPU only)")
    p.add_argument("--save", default=None, help="optional path to save annotated video (e.g. out.mp4)")
    p.add_argument("--loop", action="store_true", help="loop a video file when it ends")
    p.add_argument("--max-seconds", type=float, default=0, help="stop automatically after N seconds (0 = off)")
    return p.parse_args()


def draw_hud(frame, fps, n_det, imgsz):
    """Overlay FPS / detection count on the frame."""
    text = f"FPS: {fps:5.1f} | detections: {n_det} | imgsz: {imgsz}"
    cv2.rectangle(frame, (8, 8), (8 + 12 * len(text), 40), (0, 0, 0), -1)
    cv2.putText(frame, text, (14, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2, cv2.LINE_AA)


def main():
    args = parse_args()
    model = YOLO(args.weights)
    print(f"Loaded {args.weights} | classes: {list(model.names.values())}")

    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open video source: {args.source}")

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = None
    if args.save:
        writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), src_fps, (w, h))

    # warm-up so the first displayed FPS value is not distorted by CUDA initialisation
    dummy = np.zeros((h, w, 3), dtype=np.uint8)
    model.predict(dummy, imgsz=args.imgsz, device=args.device, half=args.half, verbose=False)

    frame_times = deque(maxlen=30)          # moving average over the last 30 frames
    t_start = time.time()
    frames = 0
    print("Running... press 'q' or ESC in the video window to quit.")

    while True:
        t0 = time.perf_counter()
        ok, frame = cap.read()
        if not ok:
            if args.loop and isinstance(source, str):
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            break

        result = model.predict(frame, imgsz=args.imgsz, conf=args.conf, iou=args.iou,
                               device=args.device, half=args.half, verbose=False)[0]
        annotated = result.plot(line_width=2, font_size=None)     # boxes + class + confidence

        frame_times.append(time.perf_counter() - t0)
        fps = len(frame_times) / sum(frame_times)
        draw_hud(annotated, fps, len(result.boxes), args.imgsz)

        if writer is not None:
            writer.write(annotated)
        cv2.imshow("YOLOv8 VisDrone - fine-tuned (press q to quit)", annotated)
        frames += 1

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if args.max_seconds and (time.time() - t_start) >= args.max_seconds:
            break

    elapsed = time.time() - t_start
    print(f"Processed {frames} frames in {elapsed:.1f}s -> average {frames / max(elapsed, 1e-9):.1f} FPS (end-to-end)")
    cap.release()
    if writer is not None:
        writer.release()
        print(f"Annotated video saved to {args.save}")
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
