
"""
Bipartite Object Matching on VIRAT Frame Pairs
Usage:
    python bipartite_match.py --index index.txt --out outputs
"""

import os
import cv2
import math
import numpy as np
from pathlib import Path
from scipy.optimize import linear_sum_assignment
import argparse

# 1.  Parsing annotation file

def parse_annotation(txt_path):
    dets = []
    if not os.path.exists(txt_path):
        return dets

    with open(txt_path, "r") as f:
        for line in f:
            parts = [p for p in line.strip().split() if p]
            if len(parts) < 8:
                continue
            try:
                obj_id = int(parts[0])
                cls = int(parts[-1])  # always last column
                x = float(parts[3])
                y = float(parts[4])
                w = float(parts[5])
                h = float(parts[6])
                dets.append((obj_id, cls, (x, y, x + w, y + h)))
            except ValueError:
                continue
    return dets


# 2.  IoU, distance, cost

def iou(a, b):
    """Compute Intersection-over-Union between two xyxy boxes."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    inter_x1, inter_y1 = max(ax1, bx1), max(ay1, by1) #origin is top left
    inter_x2, inter_y2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, inter_x2 - inter_x1), max(0, inter_y2 - inter_y1)
    inter = iw * ih
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / union if union > 0 else 0.0


def centroid(box):
    """Return (x, y) centroid of xyxy box."""
    x1, y1, x2, y2 = box
    return (x1 + x2) / 2, (y1 + y2) / 2


def distance(a, b):
    """Euclidean distance between box centroids."""
    (x1, y1), (x2, y2) = centroid(a), centroid(b)
    return math.hypot(x1 - x2, y1 - y2)


def build_cost_matrix(dets1, dets2, img_shape):
    """Compute a weighted cost matrix using IoU, distance, and class difference."""
    if not dets1 or not dets2:
        return np.zeros((len(dets1), len(dets2)))

    h, w = img_shape[:2]
    diag = math.hypot(w, h)
    C = np.zeros((len(dets1), len(dets2)), dtype=float)

    for i, (_, cls1, box1) in enumerate(dets1):
        for j, (_, cls2, box2) in enumerate(dets2):
            iou_val = iou(box1, box2)
            dist_norm = distance(box1, box2) / diag
            class_penalty = 0 if cls1 == cls2 else 1
            # weighted combination 
            cost = 0.6 * (1 - iou_val) + 0.3 * dist_norm + 0.1 * class_penalty
            C[i, j] = cost
    return C


# 3.  Visualizing result

def draw_boxes(img, dets, color_map):
    """Draw bounding boxes and class labels."""
    for idx, (obj_id, cls, box) in enumerate(dets):
        color = color_map.get(idx, (180, 180, 180))
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        label = f"id:{obj_id} cls:{cls}"
        cv2.putText(img, label, (x1, max(15, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    return img


def visualize_pair(img1, img2, dets1, dets2, row_idx, col_idx):
    """Concatenate two frames with matched color-coded boxes."""
    h = max(img1.shape[0], img2.shape[0])
    canvas = np.zeros((h, img1.shape[1] + img2.shape[1], 3), dtype=np.uint8)
    canvas[:img1.shape[0], :img1.shape[1]] = img1
    canvas[:img2.shape[0], img1.shape[1]:] = img2

    n = len(row_idx)
    colors = [tuple(np.random.randint(0, 255, 3).tolist()) for _ in range(n)]
    color_map1, color_map2 = {}, {}
    for k, (r, c) in enumerate(zip(row_idx, col_idx)):
        color_map1[r] = colors[k]
        color_map2[c] = colors[k]

    left = draw_boxes(img1.copy(), dets1, color_map1)
    right = draw_boxes(img2.copy(), dets2, color_map2)
    canvas[:img1.shape[0], :img1.shape[1]] = left
    canvas[:img2.shape[0], img1.shape[1]:] = right
    cv2.line(canvas, (img1.shape[1], 0), (img1.shape[1], h), (255, 255, 255), 2)
    return canvas


# 4.  Main


def run(index_file, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(index_file, "r") as f:
        lines = [line.strip() for line in f if line.strip()]

    empty, total = 0, 0

    for i, line in enumerate(lines, 1):
        try:
            total += 1
            f1_img, f1_ann, f2_img, f2_ann = [p.strip() for p in line.split(",")]

            img1 = cv2.imread(f1_img)
            img2 = cv2.imread(f2_img)
            if img1 is None or img2 is None:
                print(f"[!] Missing image in line {i}")
                continue

            dets1 = parse_annotation(f1_ann)
            dets2 = parse_annotation(f2_ann)

            if not dets1 or not dets2:
                empty += 1
                continue

            C = build_cost_matrix(dets1, dets2, img1.shape)
            row_idx, col_idx = linear_sum_assignment(C)

            result = visualize_pair(img1, img2, dets1, dets2, row_idx, col_idx)
            out_path = out_dir / f"pair_{i:03d}.jpg"
            cv2.imwrite(str(out_path), result)
            print(f"[OK] Saved {out_path}")

        except Exception as e:
            print(f"[ERR] line {i}: {e}")

    print(f"\nDone. {total - empty} pairs processed successfully. {empty} pairs skipped (empty detections).")
    print("Results saved in:", out_dir)


# 5.  Entry point

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Bipartite Matching using VIRAT index file")
    parser.add_argument("--index", required=True, help="Path to index.txt")
    parser.add_argument("--out", required=True, help="Output directory")
    args = parser.parse_args()

    run(args.index, args.out)
