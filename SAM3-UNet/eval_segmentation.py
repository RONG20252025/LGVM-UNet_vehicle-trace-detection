#!/usr/bin/env python3
import os
import argparse
from pathlib import Path

import numpy as np
import cv2
import pandas as pd


def read_mask(path: Path) -> np.ndarray:
    """Read GT mask as binary {0,1}."""
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    # Treat any nonzero as foreground
    return (img > 0).astype(np.uint8)


def read_pred(path: Path) -> np.ndarray:
    """
    Read prediction PNG.
    If it's binary 0/255 -> returns prob in [0,1] as float32.
    If it's grayscale 0..255 -> returns prob in [0,1].
    """
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    return (img.astype(np.float32) / 255.0).clip(0, 1)


def binarize(prob: np.ndarray, thr: float) -> np.ndarray:
    return (prob >= thr).astype(np.uint8)


def safe_div(num, den):
    return num / den if den > 0 else 0.0


def pixel_metrics(pred_bin: np.ndarray, gt_bin: np.ndarray):
    """Compute pixel-level confusion + IoU/Dice."""
    pred = pred_bin.astype(bool)
    gt = gt_bin.astype(bool)

    tp = np.logical_and(pred, gt).sum()
    fp = np.logical_and(pred, ~gt).sum()
    fn = np.logical_and(~pred, gt).sum()
    tn = np.logical_and(~pred, ~gt).sum()

    iou = safe_div(tp, (tp + fp + fn))
    dice = safe_div(2 * tp, (2 * tp + fp + fn))
    prec = safe_div(tp, (tp + fp))
    rec = safe_div(tp, (tp + fn))
    f1 = safe_div(2 * prec * rec, (prec + rec))

    return {
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
        "iou": float(iou), "dice": float(dice),
        "precision": float(prec), "recall": float(rec), "f1": float(f1)
    }


def dilate(bin_mask: np.ndarray, r: int) -> np.ndarray:
    if r <= 0:
        return bin_mask
    k = 2 * r + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    return cv2.dilate(bin_mask, kernel, iterations=1)


def connected_components(bin_mask: np.ndarray):
    """
    Returns labeled image and list of component masks (excluding background).
    """
    num, labels = cv2.connectedComponents(bin_mask.astype(np.uint8))
    comps = []
    for cid in range(1, num):
        comps.append((labels == cid).astype(np.uint8))
    return labels, comps


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(bool)
    b = b.astype(bool)
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return safe_div(inter, union)


def object_metrics(pred_bin: np.ndarray, gt_bin: np.ndarray, match_iou: float):
    """
    Simple one-to-one matching by max IoU (greedy).
    Returns object precision/recall/F1 and counts.
    """
    _, pred_comps = connected_components(pred_bin)
    _, gt_comps = connected_components(gt_bin)

    if len(pred_comps) == 0 and len(gt_comps) == 0:
        return {"obj_prec": 1.0, "obj_rec": 1.0, "obj_f1": 1.0,
                "pred_n": 0, "gt_n": 0, "matches": 0}

    # Build IoU matrix
    iou_mat = np.zeros((len(pred_comps), len(gt_comps)), dtype=np.float32)
    for i, pc in enumerate(pred_comps):
        for j, gc in enumerate(gt_comps):
            iou_mat[i, j] = mask_iou(pc, gc)

    matched_pred = set()
    matched_gt = set()
    matches = 0

    # Greedy matching
    while True:
        if iou_mat.size == 0:
            break
        i, j = np.unravel_index(np.argmax(iou_mat), iou_mat.shape)
        best = iou_mat[i, j]
        if best < match_iou:
            break
        if i in matched_pred or j in matched_gt:
            iou_mat[i, j] = -1
            continue
        matched_pred.add(i)
        matched_gt.add(j)
        matches += 1
        iou_mat[i, :] = -1
        iou_mat[:, j] = -1

    pred_n = len(pred_comps)
    gt_n = len(gt_comps)
    obj_prec = safe_div(matches, pred_n)
    obj_rec = safe_div(matches, gt_n)
    obj_f1 = safe_div(2 * obj_prec * obj_rec, (obj_prec + obj_rec))

    return {"obj_prec": float(obj_prec), "obj_rec": float(obj_rec), "obj_f1": float(obj_f1),
            "pred_n": int(pred_n), "gt_n": int(gt_n), "matches": int(matches)}


def overlay(image_rgb: np.ndarray, gt: np.ndarray, pred: np.ndarray):
    """
    Simple overlay: GT in green boundary, pred in red boundary.
    """
    out = image_rgb.copy()

    gt_edges = cv2.Canny((gt * 255).astype(np.uint8), 50, 150)
    pr_edges = cv2.Canny((pred * 255).astype(np.uint8), 50, 150)

    # draw edges
    out[gt_edges > 0] = (0, 255, 0)
    out[pr_edges > 0] = (255, 0, 0)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val_images", type=str, default="data/ships/val/images")
    ap.add_argument("--val_masks", type=str, default="data/ships/val/masks")
    ap.add_argument("--pred_dir", type=str, default="runs/sam3_ssdd_wsl/preds_ep10")
    ap.add_argument("--out_dir", type=str, default="runs/sam3_ssdd_wsl/eval_ep10")
    ap.add_argument("--thresholds", type=str, default="0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9")
    ap.add_argument("--dilate_radii", type=str, default="0,1,2,3,5")
    ap.add_argument("--obj_match_ious", type=str, default="0.10,0.25,0.50")
    ap.add_argument("--save_topk", type=int, default=25)
    args = ap.parse_args()

    val_images = Path(args.val_images)
    val_masks = Path(args.val_masks)
    pred_dir = Path(args.pred_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    thresholds = [float(x) for x in args.thresholds.split(",")]
    radii = [int(x) for x in args.dilate_radii.split(",")]
    obj_match_ious = [float(x) for x in args.obj_match_ious.split(",")]

    # Match by filename stem
    gt_paths = sorted(val_masks.glob("*.png"))
    if not gt_paths:
        raise RuntimeError(f"No GT masks found in {val_masks}")

    # Build lookup for preds
    pred_lookup = {p.name: p for p in pred_dir.glob("*.png")}
    missing = [p.name for p in gt_paths if p.name not in pred_lookup]
    if missing:
        print(f"[WARN] Missing {len(missing)} predictions (showing first 10): {missing[:10]}")

    rows = []
    # For galleries (choose one threshold for ranking; we’ll use 0.5)
    rank_thr = 0.5

    per_image_rank = []

    for gt_path in gt_paths:
        fname = gt_path.name
        if fname not in pred_lookup:
            continue

        gt = read_mask(gt_path)
        prob = read_pred(pred_lookup[fname])

        # Load corresponding RGB (pseudo-RGB) image if available
        img_path = val_images / fname
        img_rgb = None
        if img_path.exists():
            img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            if img is not None:
                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        for thr in thresholds:
            pred = binarize(prob, thr)

            pm = pixel_metrics(pred, gt)

            # relaxed metrics
            relaxed = {}
            for r in radii:
                gt_d = dilate(gt, r)
                relaxed[f"iou_gt_dilate_r{r}"] = mask_iou(pred, gt_d)

            # object metrics
            om = {}
            for m in obj_match_ious:
                d = object_metrics(pred, gt, match_iou=m)
                om[f"obj_f1_iou{m:.2f}"] = d["obj_f1"]
                om[f"obj_prec_iou{m:.2f}"] = d["obj_prec"]
                om[f"obj_rec_iou{m:.2f}"] = d["obj_rec"]
                om[f"pred_n_iou{m:.2f}"] = d["pred_n"]
                om[f"gt_n_iou{m:.2f}"] = d["gt_n"]
                om[f"matches_iou{m:.2f}"] = d["matches"]

            row = {"file": fname, "thr": thr, **pm, **relaxed, **om}
            rows.append(row)

        # ranking images by errors at rank_thr
        pred_rank = binarize(prob, rank_thr)
        pm_rank = pixel_metrics(pred_rank, gt)
        per_image_rank.append((fname, pm_rank["iou"], pm_rank["fp"], pm_rank["fn"], pm_rank["precision"], pm_rank["recall"], pm_rank["dice"]))

        # Save overlay for rank_thr
        if img_rgb is not None:
            ov = overlay(img_rgb, gt, pred_rank)
            out_png = out_dir / "overlays_thr0.50"
            out_png.mkdir(exist_ok=True, parents=True)
            cv2.imwrite(str(out_png / fname), cv2.cvtColor(ov, cv2.COLOR_RGB2BGR))

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "metrics_all_thresholds.csv", index=False)

    # Aggregate across images for each threshold
    agg = df.groupby("thr").mean(numeric_only=True).reset_index()
    agg.to_csv(out_dir / "metrics_threshold_sweep_mean.csv", index=False)

    # Save best thresholds by different objectives
    def best_by(col):
        if col not in agg.columns:
            return None
        i = int(agg[col].idxmax())
        return float(agg.loc[i, "thr"]), float(agg.loc[i, col])

    best = {
        "best_dice": best_by("dice"),
        "best_iou": best_by("iou"),
        "best_f1": best_by("f1"),
        "best_obj_f1_iou0.25": best_by("obj_f1_iou0.25") if "obj_f1_iou0.25" in agg.columns else None,
    }
    pd.DataFrame([best]).to_json(out_dir / "best_thresholds.json", indent=2)

    # Per-image ranking table (at 0.5)
    rank_df = pd.DataFrame(per_image_rank, columns=["file", "iou", "fp", "fn", "precision", "recall", "dice"])
    rank_df.to_csv(out_dir / "per_image_thr0.50.csv", index=False)

    # Save top-k worst IoU overlays (already saved all; this just records list)
    worst = rank_df.sort_values("iou").head(args.save_topk)
    worst.to_csv(out_dir / f"worst_{args.save_topk}_by_iou_thr0.50.csv", index=False)

    print(f"[OK] Wrote:\n- {out_dir/'metrics_all_thresholds.csv'}\n- {out_dir/'metrics_threshold_sweep_mean.csv'}\n- {out_dir/'best_thresholds.json'}\n- {out_dir/'per_image_thr0.50.csv'}\n- {out_dir/'overlays_thr0.50/'}")


if __name__ == "__main__":
    main()
