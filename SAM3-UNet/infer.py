#!/usr/bin/env python3
import argparse
import os
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torchvision import transforms

from SAM3UNet import SAM3UNet

Image.MAX_IMAGE_PIXELS = None  # allow large SAR tiles


def iter_images(path: Path):
    if path.is_file():
        if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff"}:
            yield path
        return
    for p in sorted(path.iterdir()):
        if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff"}:
            yield p


def load_image_rgb(path: Path):
    with open(path, "rb") as f:
        img = Image.open(f)
        return img.convert("RGB")


def build_transform(size: int):
    return transforms.Compose(
        [
            transforms.Resize((size, size)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )


def predict_tile(model, tensor, device):
    with torch.no_grad():
        res = model(tensor.to(device))
        res = res.sigmoid().cpu().numpy().squeeze()
    return res


def tiled_infer(model, img, tfm, device, tile_size, stride):
    w, h = img.size
    prob_sum = np.zeros((h, w), dtype=np.float32)
    prob_cnt = np.zeros((h, w), dtype=np.float32)

    for y in range(0, h, stride):
        for x in range(0, w, stride):
            tile_w = min(tile_size, w - x)
            tile_h = min(tile_size, h - y)
            tile = img.crop((x, y, x + tile_w, y + tile_h))
            if tile_w != tile_size or tile_h != tile_size:
                pad_img = Image.new("RGB", (tile_size, tile_size))
                pad_img.paste(tile, (0, 0))
                tile = pad_img
            tensor = tfm(tile).unsqueeze(0)
            pred = predict_tile(model, tensor, device)
            pred = pred[:tile_h, :tile_w]
            prob_sum[y : y + tile_h, x : x + tile_w] += pred
            prob_cnt[y : y + tile_h, x : x + tile_w] += 1.0

    prob = prob_sum / np.maximum(prob_cnt, 1e-6)
    return prob


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=str, required=True, help="path to model checkpoint")
    ap.add_argument("--input", type=str, required=True, help="image file or directory")
    ap.add_argument("--out-dir", type=str, required=True, help="output directory for predictions")
    ap.add_argument("--img-size", type=int, default=336, help="model input size (default: 336)")
    ap.add_argument("--tile", action="store_true", help="run tiled inference on large images")
    ap.add_argument("--tile-size", type=int, default=336, help="tile size for tiled inference")
    ap.add_argument("--stride", type=int, default=336, help="stride for tiled inference")
    ap.add_argument(
        "--minmax",
        action="store_true",
        help="apply per-image min-max normalization before saving",
    )
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SAM3UNet(img_size=args.img_size).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device), strict=True)
    model.eval()

    tfm = build_transform(args.img_size)
    in_path = Path(args.input)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for img_path in iter_images(in_path):
        img = load_image_rgb(img_path)
        orig_w, orig_h = img.size
        if args.tile:
            prob = tiled_infer(
                model,
                img,
                tfm,
                device,
                tile_size=args.tile_size,
                stride=args.stride,
            )
        else:
            image = tfm(img).unsqueeze(0).to(device)
            with torch.no_grad():
                res = model(image)
                res = F.upsample(res, size=(orig_h, orig_w), mode="bilinear", align_corners=False)
                prob = res.sigmoid().cpu().numpy().squeeze()

        if args.minmax:
            prob = (prob - prob.min()) / (prob.max() - prob.min() + 1e-8)
        res = (prob * 255).astype(np.uint8)

        out_path = out_dir / f"{img_path.stem}.png"
        Image.fromarray(res).save(out_path)
        print(f"[OK] {img_path.name} -> {out_path}")


if __name__ == "__main__":
    main()
