#!/usr/bin/env python3
"""Extract SuperPoint features and dump SGF1 binary files + prepared PNGs for SuperGlue board deployment.

SGF1 binary format (little-endian):
  - magic: 4 bytes ("SGF1")
  - header: 3 x int32 (n, dim=256, reserved=0)
  - kpts: float32[n, 2]  (x, y pixel coordinates in prepared image)
  - scores: float32[n]   (SuperPoint keypoint confidence scores)
  - desc: float32[n, 256] (L2-normalized descriptors)
"""

import argparse
import struct
import sys
from pathlib import Path

import cv2
import kornia
import numpy as np
import torch


def extract_prepared(extractor, img_bgr: np.ndarray, resize_short: int = 480):
    img_rgb = img_bgr[..., ::-1].copy()
    img_t = torch.from_numpy(img_rgb.transpose(2, 0, 1) / 255.0).float().unsqueeze(0)
    resized = kornia.geometry.transform.resize(
        img_t, resize_short, side="short", antialias=True, align_corners=None
    )
    prepared_rgb = np.clip(resized[0].permute(1, 2, 0).numpy() * 255.0, 0, 255).round().astype(np.uint8)
    gray = 0.299 * resized[:, 0:1] + 0.587 * resized[:, 1:2] + 0.114 * resized[:, 2:3]
    with torch.no_grad():
        pred = extractor({"image": gray})
    kpts = pred["keypoints"][0].cpu().numpy().astype(np.float32)       # [N, 2]
    scores = pred["scores"][0].cpu().numpy().astype(np.float32)        # [N]
    desc = pred["descriptors"][0].cpu().numpy().T.astype(np.float32)   # [N, 256]
    norm = np.linalg.norm(desc, axis=1, keepdims=True)
    desc = desc / np.maximum(norm, 1e-12)
    return kpts, scores, desc, prepared_rgb


def save_sgf1(path: Path, kpts: np.ndarray, scores: np.ndarray, desc: np.ndarray):
    n = int(kpts.shape[0])
    assert 0 < n <= 512 and desc.shape == (n, 256) and scores.shape == (n,)
    with open(path, "wb") as f:
        f.write(b"SGF1")
        f.write(struct.pack("<iii", n, 256, 0))
        f.write(np.ascontiguousarray(kpts, dtype="<f4").tobytes())
        f.write(np.ascontiguousarray(scores, dtype="<f4").tobytes())
        f.write(np.ascontiguousarray(desc, dtype="<f4").tobytes())
    print(f"  {path.name}: {n} keypoints, scores[{n}], desc[{n},256]")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image0", required=True)
    parser.add_argument("--image1", required=True)
    parser.add_argument("--train-dir", default="/media/sunbingyang/data/sunbingyang/rsd/supported_algorithms/superglue/train")
    parser.add_argument("--resize", type=int, default=480)
    parser.add_argument("--max-num-keypoints", type=int, default=512)
    parser.add_argument("--detection-threshold", type=float, default=0.0)
    parser.add_argument("--nms-radius", type=int, default=3)
    parser.add_argument("--out-dir", default="features")
    args = parser.parse_args()

    sys.path.insert(0, str(Path(args.train_dir).resolve()))
    from models.superpoint import SuperPoint

    extractor = SuperPoint({
        "nms_radius": args.nms_radius,
        "keypoint_threshold": args.detection_threshold,
        "max_keypoints": args.max_num_keypoints,
    }).eval()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for idx, img_path in enumerate([args.image0, args.image1]):
        img_bgr = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise FileNotFoundError(f"Cannot read {img_path}")
        kpts, scores, desc, prepared_rgb = extract_prepared(extractor, img_bgr, resize_short=args.resize)
        save_sgf1(out_dir / f"feat{idx}.bin", kpts, scores, desc)
        cv2.imwrite(str(out_dir / f"image{idx}_prepared.png"), prepared_rgb[..., ::-1])
        h, w = prepared_rgb.shape[:2]
        print(f"  image{idx}_prepared.png: {w}x{h}")


if __name__ == "__main__":
    main()
