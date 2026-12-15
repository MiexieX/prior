#!/usr/bin/env python
"""Extract rad-dino features for the auxiliary view of each study.

The PriorRG annotation stores one anchor image plus `auxiliary_references`
(often a lateral/PA/LL view).  This script extracts CLS + patch-mean features
for the first auxiliary image, keyed by the same composite id as the probe
cache.

Usage:
  python local/tools/extract_aux_features.py \
    --ann_path data/mimic_cxr/priorrg_mimic_cxr_annotation.json \
    --split val --out_dir experiments/mimic_cxr/aux_cache
"""
import argparse
import json
import os

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from transformers import AutoImageProcessor, AutoModel


class AuxDataset(Dataset):
    def __init__(self, ann_path, split, images_dir, processor, limit=None):
        items = json.load(open(ann_path))[split]
        self.items = []
        for it in items:
            aux = it.get("auxiliary_references") or {}
            paths = aux.get("image_path") or []
            if not paths:
                continue
            self.items.append((it, paths[0], (aux.get("view_position") or [""])[0]))
        if limit:
            self.items = self.items[:limit]
        self.images_dir = images_dir
        self.processor = processor

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        it, rel_path, view = self.items[idx]
        image = Image.open(os.path.join(self.images_dir, rel_path)).convert("RGB")
        pixel = self.processor(image, return_tensors="pt").pixel_values[0]
        sid = f"{it['subject_id']}_{it['study_id']}_{it['id']}"
        return sid, pixel, view


@torch.no_grad()
def encode(backbone, pixel_values):
    out = backbone(pixel_values=pixel_values).last_hidden_state
    cls = out[:, 0]
    mean = out[:, 1:].mean(dim=1)
    return torch.cat([cls, mean], dim=-1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ann_path", default="data/mimic_cxr/priorrg_mimic_cxr_annotation.json")
    p.add_argument("--split", required=True)
    p.add_argument("--images_dir", default="/srv/datasets/mimic_cxr/images")
    p.add_argument("--rad_dino_path", default="checkpoints/microsoft/rad-dino")
    p.add_argument("--out_dir", default="experiments/mimic_cxr/aux_cache")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--num_workers", type=int, default=6)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    processor = AutoImageProcessor.from_pretrained(args.rad_dino_path)
    backbone = AutoModel.from_pretrained(args.rad_dino_path).to(args.device).eval()
    ds = AuxDataset(args.ann_path, args.split, args.images_dir, processor, limit=args.limit)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, drop_last=False)
    ids, feats, views = [], [], []
    for step, (sid, pixel, view) in enumerate(loader):
        f = encode(backbone, pixel.to(args.device))
        ids.extend(sid)
        feats.append(f.cpu())
        views.extend(view)
        if (step + 1) % 20 == 0:
            print(f"[{args.split}] {step + 1}/{len(loader)}", flush=True)
    np.savez(os.path.join(args.out_dir, f"{args.split}.npz"),
             ids=np.array(ids),
             f_aux=torch.cat(feats).numpy().astype(np.float32),
             view=np.array(views))
    print(f"saved {len(ids)} aux features -> {args.out_dir}/{args.split}.npz")


if __name__ == "__main__":
    main()
