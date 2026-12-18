#!/usr/bin/env python3
"""SuperGlue 2-stage (part1 + part2) PyBSNN on-board inference demo for Aura C1200."""

import argparse
import ctypes
import glob
import json
import os
import struct
import sys
import time

import cv2
import numpy as np
import pybsnn
from pybsnn import BSNNLite


def _load_sg_ops():
    so_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "libsuperglue_ops.so")
    if not os.path.isfile(so_path):
        return None
    try:
        lib = ctypes.CDLL(so_path)
        lib.log_sinkhorn_f32.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
            ctypes.c_float, ctypes.c_int, ctypes.c_void_p,
        ]
        lib.log_sinkhorn_f32.restype = None
        return lib
    except OSError:
        return None


_SG_OPS = _load_sg_ops()

SG_MAX_KPTS = 512
SG_DESC_DIM = 256
SG_FEAT_MAGIC = b"SGF1"
SG_MASK_NEG_BIAS = -32.0

BIN_SCORES = {
    "outdoor": 4.41237974,
    "indoor": 2.34571481,
}


def load_feat(path):
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != SG_FEAT_MAGIC:
            raise ValueError(f"Invalid SGF1 magic in {path}: {magic!r}")
        header = f.read(12)
        n, dim, _reserved = struct.unpack("<iii", header)
        if n <= 0 or n > SG_MAX_KPTS or dim != SG_DESC_DIM:
            raise ValueError(f"Unsupported SGF1 shape n={n}, dim={dim} in {path}")
        kpts = np.frombuffer(f.read(n * 2 * 4), dtype="<f4").reshape(n, 2).copy()
        scores = np.frombuffer(f.read(n * 4), dtype="<f4").reshape(n).copy()
        desc = np.frombuffer(f.read(n * dim * 4), dtype="<f4").reshape(n, dim).copy()
    return kpts, scores, desc


def _quant_round(arr, scale, low, high, dtype):
    if hasattr(pybsnn, "quantize") and dtype in (np.int8, np.uint8, np.int16):
        dt_str = {np.int8: "int8", np.uint8: "uint8", np.int16: "int16"}[dtype]
        return pybsnn.quantize(arr, float(scale), dtype=dt_str, rounding="round_half_up")
    q = np.floor(arr.astype(np.float32) / np.float32(scale) + 0.5)
    return np.clip(q, low, high).astype(dtype)


def _detect_platform() -> str:
    env = os.environ.get("BST_PLATFORM", "").strip().lower()
    if env in ("a1000", "c1200"):
        return env
    parts = []
    for p in ("/proc/device-tree/compatible", "/proc/device-tree/model", "/etc/os-release"):
        try:
            with open(p, "rb") as f:
                parts.append(f.read().decode("utf-8", errors="ignore"))
        except OSError:
            pass
    try:
        parts.append(" ".join(os.uname()))
    except AttributeError:
        pass
    return "a1000" if "a1000" in " ".join(parts).lower() else "c1200"


def _find_meta_file(model_dir):
    metas = sorted(glob.glob(os.path.join(model_dir, "*.meta")))
    if not metas:
        raise FileNotFoundError(f"No .meta file found in {model_dir}")
    return metas[0]


def _load_meta_tensors(model_dir, key="in_tensors"):
    meta_path = _find_meta_file(model_dir)
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    section = meta.get(key, {})
    num = int(section.get("num", 0))
    specs = []
    for i in range(num):
        t = section[f"tensor_{i}"]
        tname = t.get("tensor_name") or t.get("name")
        scales = t.get("dequant_scale") or []
        scale = float(scales[0]) if scales else 1.0
        specs.append({
            "name": tname,
            "dtype": t.get("dtype", "INT8"),
            "dorder": t.get("dorder", "WHD"),
            "pitch": [int(x) for x in t["Dim"]["pitch"]],
            "size": [int(x) for x in t["Dim"]["size"]],
            "scale": scale,
        })
    return specs


def _pack_tensor(arr_chw, spec):
    dtype_str = spec["dtype"]
    dorder = spec["dorder"]
    pitch = spec["pitch"]
    scale = spec["scale"]
    c, h, w = arr_chw.shape

    if dtype_str == "INT16":
        np_dt, lo, hi = np.int16, -32768, 32767
    elif dtype_str == "UINT8":
        np_dt, lo, hi = np.uint8, 0, 255
    else:
        np_dt, lo, hi = np.int8, -128, 127

    if dorder == "DWH":
        buf = np.zeros((pitch[2], pitch[1], pitch[0]), dtype=np_dt)
        arr_hwc = np.transpose(arr_chw, (1, 2, 0))
        buf[:h, :w, :c] = _quant_round(arr_hwc, scale, lo, hi, np_dt)
    else:
        buf = np.zeros((pitch[2], pitch[1], pitch[0]), dtype=np_dt)
        buf[:c, :h, :w] = _quant_round(arr_chw, scale, lo, hi, np_dt)
    return np.ascontiguousarray(buf).view(np.uint8).ravel()


def log_optimal_transport_np(scores, alpha, iters=20):
    sc = np.ascontiguousarray(scores, dtype=np.float32)
    m, n = sc.shape
    if _SG_OPS is not None:
        out = np.empty((m + 1, n + 1), dtype=np.float32)
        _SG_OPS.log_sinkhorn_f32(sc.ctypes.data, int(m), int(n), float(alpha), int(iters), out.ctypes.data)
        return out
    couplings = np.full((m + 1, n + 1), float(alpha), dtype=np.float32)
    couplings[:m, :n] = sc
    norm = np.float32(-np.log(float(m + n)))
    log_mu = np.full(m + 1, norm, dtype=np.float32)
    log_mu[m] = np.float32(np.log(float(n))) + norm
    log_nu = np.full(n + 1, norm, dtype=np.float32)
    log_nu[n] = np.float32(np.log(float(m))) + norm
    u = np.zeros(m + 1, dtype=np.float32)
    v = np.zeros(n + 1, dtype=np.float32)
    buf = np.empty_like(couplings)
    for _ in range(iters):
        np.add(couplings, v[None, :], out=buf)
        m_row = buf.max(axis=1)
        np.subtract(buf, m_row[:, None], out=buf)
        np.exp(buf, out=buf)
        u = log_mu - (m_row + np.log(buf.sum(axis=1)))

        np.add(couplings, u[:, None], out=buf)
        m_col = buf.max(axis=0)
        np.subtract(buf, m_col[None, :], out=buf)
        np.exp(buf, out=buf)
        v = log_nu - (m_col + np.log(buf.sum(axis=0)))
    np.add(couplings, u[:, None], out=couplings)
    np.add(couplings, v[None, :], out=couplings)
    couplings -= norm
    return couplings


class SuperGlueDemo:
    def __init__(self, model1_dir, model2_dir=None, bin_score=4.41237974, sinkhorn_iters=20, threshold=0.2, max_draw=SG_MAX_KPTS):
        self.bin_score = float(bin_score)
        self.sinkhorn_iters = int(sinkhorn_iters)
        self.threshold = float(threshold)
        self.max_draw = int(max_draw)
        self.in1_specs = _load_meta_tensors(model1_dir, "in_tensors")
        self.out1_specs = _load_meta_tensors(model1_dir, "out_tensors")
        self.model1 = BSNNLite(model1_dir)
        self.two_stage = model2_dir is not None
        if self.two_stage:
            self.in2_specs = _load_meta_tensors(model2_dir, "in_tensors")
            self.out2_specs = _load_meta_tensors(model2_dir, "out_tensors")
            self.model2 = BSNNLite(model2_dir)

    def _make_base_tensors(self, kpts0, scores0, desc0, w0, h0, kpts1, scores1, desc1, w1, h1):
        def make_one(kpts, scores, desc, w, h):
            n = min(len(kpts), SG_MAX_KPTS)
            center = np.array([w / 2.0, h / 2.0], dtype=np.float32)
            scaling = float(max(w, h)) * 0.7
            k_norm = (kpts[:n] - center[None, :]) / scaling
            k_arr = np.zeros((2, 1, SG_MAX_KPTS), dtype=np.float32)
            s_arr = np.zeros((1, 1, SG_MAX_KPTS), dtype=np.float32)
            d_arr = np.zeros((SG_DESC_DIM, 1, SG_MAX_KPTS), dtype=np.float32)
            m_arr = np.full((1, 1, SG_MAX_KPTS), SG_MASK_NEG_BIAS, dtype=np.float32)
            k_arr[:, 0, :n] = k_norm.T
            s_arr[0, 0, :n] = scores[:n]
            d_arr[:, 0, :n] = desc[:n].T
            m_arr[0, 0, :n] = 0.0
            return k_arr, s_arr, d_arr, m_arr

        k0, s0, d0, m0 = make_one(kpts0, scores0, desc0, w0, h0)
        k1, s1, d1, m1 = make_one(kpts1, scores1, desc1, w1, h1)
        return {
            "kpts0": k0, "kpts1": k1,
            "scores0": s0, "scores1": s1,
            "desc0": d0, "desc1": d1,
            "mask0": m0, "mask1": m1,
        }

    def _unpack_desc_out_to_chw(self, raw_out, spec):
        arr = np.asarray(raw_out, dtype=np.float32)
        if arr.shape == (2, SG_MAX_KPTS, SG_DESC_DIM):
            return np.transpose(arr, (2, 0, 1))
        if arr.shape == (1, 2, SG_MAX_KPTS, SG_DESC_DIM):
            return np.transpose(arr[0], (2, 0, 1))
        if arr.shape == (SG_DESC_DIM, 2, SG_MAX_KPTS):
            return arr
        if arr.shape == (1, SG_DESC_DIM, 2, SG_MAX_KPTS):
            return arr[0]
        if spec["dorder"] == "DWH":
            return np.transpose(arr.reshape(2, SG_MAX_KPTS, SG_DESC_DIM), (2, 0, 1))
        return arr.reshape(SG_DESC_DIM, 2, SG_MAX_KPTS)

    def postprocess(self, raw_scores, kpts0, kpts1):
        scores = np.asarray(raw_scores, dtype=np.float32).reshape(SG_MAX_KPTS, SG_MAX_KPTS)
        n0 = min(kpts0.shape[0], SG_MAX_KPTS)
        n1 = min(kpts1.shape[0], SG_MAX_KPTS)
        z = log_optimal_transport_np(scores[:n0, :n1], self.bin_score, iters=self.sinkhorn_iters)
        z_valid = z[:n0, :n1]
        idx0 = np.argmax(z_valid, axis=1)
        idx1 = np.argmax(z_valid, axis=0)
        max_vals0 = z_valid[np.arange(n0), idx0]
        mutual0 = (np.arange(n0) == idx1[idx0])
        mscores0 = np.where(mutual0, np.exp(max_vals0), 0.0).astype(np.float32)
        valid0 = mutual0 & (mscores0 > self.threshold)

        sel0 = np.nonzero(valid0)[0].astype(np.int32)
        sel1 = idx0[sel0].astype(np.int32)
        confs = mscores0[sel0]
        pts0 = kpts0[sel0] if len(sel0) > 0 else np.zeros((0, 2), dtype=np.float32)
        pts1 = kpts1[sel1] if len(sel1) > 0 else np.zeros((0, 2), dtype=np.float32)
        return {"count": len(sel0), "idx0": sel0, "idx1": sel1, "scores": confs, "pts0": pts0, "pts1": pts1}

    def draw_matches(self, img0, img1, n_kpts0, n_kpts1, matches):
        canvas_h, title_h, panel_gap = 450, 24, 24
        image_h = canvas_h - title_h
        scale0 = float(image_h) / float(img0.shape[0])
        scale1 = float(image_h) / float(img1.shape[0])
        draw_w0 = int(round(img0.shape[1] * scale0))
        draw_w1 = int(round(img1.shape[1] * scale1))
        image_y, image_x1 = title_h, draw_w0 + panel_gap

        draw0 = cv2.resize(img0, (draw_w0, image_h), interpolation=cv2.INTER_AREA if scale0 < 1.0 else cv2.INTER_LINEAR)
        draw1 = cv2.resize(img1, (draw_w1, image_h), interpolation=cv2.INTER_AREA if scale1 < 1.0 else cv2.INTER_LINEAR)
        canvas = np.full((canvas_h, draw_w0 + panel_gap + draw_w1, 3), 255, dtype=np.uint8)
        canvas[image_y : image_y + image_h, 0:draw_w0] = draw0
        canvas[image_y : image_y + image_h, image_x1 : image_x1 + draw_w1] = draw1

        lime, black, white = (0, 255, 0), (0, 0, 0), (255, 255, 255)
        count = matches["count"]
        order = np.argsort(-matches["scores"], kind="stable")[: self.max_draw] if 0 <= self.max_draw < count else np.arange(count)

        overlay = canvas.copy()
        for k in order:
            p0 = (int(round(matches["pts0"][k, 0] * scale0)), int(round(image_y + matches["pts0"][k, 1] * scale0)))
            p1 = (int(round(image_x1 + matches["pts1"][k, 0] * scale1)), int(round(image_y + matches["pts1"][k, 1] * scale1)))
            cv2.line(overlay, p0, p1, lime, 1, cv2.LINE_AA)
        cv2.addWeighted(overlay, 0.35, canvas, 0.65, 0.0, canvas)
        for k in order:
            p0 = (int(round(matches["pts0"][k, 0] * scale0)), int(round(image_y + matches["pts0"][k, 1] * scale0)))
            p1 = (int(round(image_x1 + matches["pts1"][k, 0] * scale1)), int(round(image_y + matches["pts1"][k, 1] * scale1)))
            cv2.circle(canvas, p0, 2, lime, cv2.FILLED, cv2.LINE_AA)
            cv2.circle(canvas, p1, 2, lime, cv2.FILLED, cv2.LINE_AA)

        cv2.putText(canvas, f"image0 ({n_kpts0} keypoints)", (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, black, 1, cv2.LINE_AA)
        cv2.putText(canvas, f"image1 ({n_kpts1} keypoints)", (image_x1 + 8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, black, 1, cv2.LINE_AA)
        match_text = f"SuperGlue: {count} matches"
        cv2.putText(canvas, match_text, (8, image_y + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, black, 3, cv2.LINE_AA)
        cv2.putText(canvas, match_text, (8, image_y + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, white, 1, cv2.LINE_AA)
        return canvas

    def run(self, feat0_path, feat1_path, img0_path, img1_path, warmup=1, loops=3):
        img0 = cv2.imread(img0_path, cv2.IMREAD_COLOR)
        img1 = cv2.imread(img1_path, cv2.IMREAD_COLOR)
        if img0 is None or img1 is None:
            raise FileNotFoundError(f"Could not read images {img0_path} or {img1_path}")
        kpts0, scores0, desc0 = load_feat(feat0_path)
        kpts1, scores1, desc1 = load_feat(feat1_path)
        h0, w0 = img0.shape[:2]
        h1, w1 = img1.shape[:2]

        tmap = self._make_base_tensors(kpts0, scores0, desc0, w0, h0, kpts1, scores1, desc1, w1, h1)
        in1 = [_pack_tensor(tmap[spec["name"]], spec) for spec in self.in1_specs]

        def infer_once():
            out1 = self.model1.inference(in1)
            if not self.two_stage:
                return out1[0]
            desc_chw = self._unpack_desc_out_to_chw(out1[0], self.out1_specs[0])
            tmap2 = {"desc": desc_chw, "mask0": tmap["mask0"], "mask1": tmap["mask1"]}
            in2 = [_pack_tensor(tmap2[spec["name"]], spec) for spec in self.in2_specs]
            out2 = self.model2.inference(in2)
            return out2[0]

        for _ in range(warmup):
            _ = infer_once()
        times = []
        final_scores = None
        for _ in range(loops):
            t0 = time.perf_counter()
            final_scores = infer_once()
            times.append((time.perf_counter() - t0) * 1000.0)
        med_ms = float(np.median(times))
        print(f"-> bsnn model inference time : {med_ms:.3f} ms ({1000.0 / med_ms:.2f} FPS)")
        matches = self.postprocess(final_scores, kpts0, kpts1)
        vis = self.draw_matches(img0, img1, kpts0.shape[0], kpts1.shape[0], matches)
        return matches, vis


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(description="SuperGlue PyBSNN on-board demo (2-stage)")
    parser.add_argument("variant", nargs="?", default="outdoor", choices=["outdoor", "indoor"])
    parser.add_argument("--model1", default=None, help="Path to part1 BSNN model directory")
    parser.add_argument("--model2", default=None, help="Path to part2 BSNN model directory")
    parser.add_argument("--feat0", default=os.path.normpath(os.path.join(base_dir, "../../test_data/feat0.bin")))
    parser.add_argument("--feat1", default=os.path.normpath(os.path.join(base_dir, "../../test_data/feat1.bin")))
    parser.add_argument("--img0", default=os.path.normpath(os.path.join(base_dir, "../../test_data/image0_prepared.png")))
    parser.add_argument("--img1", default=os.path.normpath(os.path.join(base_dir, "../../test_data/image1_prepared.png")))
    parser.add_argument("--bin-score", type=float, default=None)
    parser.add_argument("--sinkhorn-iters", type=int, default=20)
    parser.add_argument("--threshold", type=float, default=0.2)
    parser.add_argument("--max-draw", type=int, default=SG_MAX_KPTS)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    model1_dir = args.model1 or os.path.normpath(
        os.path.join(base_dir, f"../../model/{_detect_platform()}/superglue_{args.variant}-part1-{_detect_platform()}")
    )
    model2_dir = args.model2 or os.path.normpath(
        os.path.join(base_dir, f"../../model/{_detect_platform()}/superglue_{args.variant}-part2-{_detect_platform()}")
    )
    bin_score = args.bin_score if args.bin_score is not None else BIN_SCORES[args.variant]
    output = args.output or f"pybsnn_superglue_{args.variant}_result.jpg"

    print(f"Running SuperGlue ({args.variant}) PyBSNN Demo...")
    print(f"Model1: {model1_dir}")
    print(f"Model2: {model2_dir}")
    demo = SuperGlueDemo(model1_dir, model2_dir, bin_score=bin_score, sinkhorn_iters=args.sinkhorn_iters,
                         threshold=args.threshold, max_draw=args.max_draw)
    matches, vis = demo.run(args.feat0, args.feat1, args.img0, args.img1)
    print(f"Matched {matches['count']} keypoint pairs (threshold={args.threshold}, bin_score={bin_score:.4f}).")
    cv2.imwrite(output, vis)
    print(f"Saved result to {output}")
    sys.exit(0 if matches["count"] > 0 else 1)


if __name__ == "__main__":
    main()
