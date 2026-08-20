"""
PPE & Safety Helmet Detection - Standalone Inference Script.

Usage Examples:
    python src/predict.py --weights runs/detect/train/weights/best.pt --source sample.jpg
    python src/predict.py --weights yolov8s.pt --source test_video.mp4 --conf 0.35 --save
"""

import argparse
import os
import sys
import time
from pathlib import Path
from typing import List

import cv2
from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run inference using fine-tuned YOLOv8 on PPE images or videos."
    )
    parser.add_argument(
        "--weights",
        type=str,
        default="runs/detect/train/weights/best.pt",
        help="Path to trained YOLOv8 model weights (.pt file). Defaults to best.pt or yolov8s.pt",
    )
    parser.add_argument(
        "--source",
        type=str,
        required=True,
        help="Path to input image, directory of images, or video file.",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Confidence threshold for object detection (default: 0.25).",
    )
    parser.add_argument(
        "--iou",
        type=float,
        default=0.45,
        help="NMS IoU threshold (default: 0.45).",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Inference image resolution (default: 640).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="",
        help="Inference device: 'cpu', 'cuda', '0', etc. Defaults to auto.",
    )
    parser.add_argument(
        "--save",
        action="store_true",
        default=True,
        help="Save annotated images or videos to output directory.",
    )
    parser.add_argument(
        "--project",
        type=str,
        default="runs/detect",
        help="Project output directory.",
    )
    parser.add_argument(
        "--name",
        type=str,
        default="predict",
        help="Experiment output folder name.",
    )
    return parser.parse_args()


def run_inference(args):
    weights_path = args.weights
    if not os.path.exists(weights_path):
        print(f"[!] Warning: Specified weights '{weights_path}' not found.")
        print(f"[*] Falling back to default 'yolov8s.pt' pretrained checkpoint.")
        weights_path = "yolov8s.pt"

    print(f"[*] Loading model: {weights_path}")
    model = YOLO(weights_path)

    print(f"[*] Running inference on source: {args.source}")
    print(f"[*] Settings -> Confidence: {args.conf} | IoU: {args.iou} | Image Size: {args.imgsz}")

    start_time = time.time()
    results = model.predict(
        source=args.source,
        conf=args.conf,
        iou=args.iou,
        imgsz=args.imgsz,
        device=args.device if args.device else None,
        save=args.save,
        project=args.project,
        name=args.name,
        exist_ok=True,
    )
    elapsed = time.time() - start_time

    print(f"\n[+] Inference completed in {elapsed:.2f} seconds.")

    # Summary of detections
    for i, res in enumerate(results):
        boxes = res.boxes
        if boxes is not None and len(boxes) > 0:
            classes = [model.names[int(c)] for c in boxes.cls.cpu().numpy()]
            print(f"--- Frame / Item {i + 1} ({Path(res.path).name}) ---")
            print(f"    Total Detections: {len(boxes)}")
            for cls_name in set(classes):
                print(f"    - {cls_name}: {classes.count(cls_name)}")
        else:
            print(f"--- Frame / Item {i + 1} ({Path(res.path).name}): No objects detected above threshold.")

    if args.save:
        save_dir = Path(args.project) / args.name
        print(f"\n[+] Annotated outputs saved to: {save_dir.resolve()}")


def main():
    args = parse_args()
    run_inference(args)


if __name__ == "__main__":
    main()
