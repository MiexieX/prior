#!/usr/bin/env python
"""Inference-time clinical-consensus reranking pilot (reference-free selection).

For each study:
  - generate N candidates with diverse beam search (official Stage-2 model)
  - label each candidate with CheXbert
  - select the candidate with the highest mean clinical agreement with the
    other candidates (CheXbert consensus; no reference report is used)
  - evaluate the selected reports against references afterwards

Usage:
  python local/tools/rerank_pilot.py \
    --ann_path /tmp/change_pilot/pilot_ann.json \
    --ckpt_path checkpoints/priorrg/mimic-cxr/report-generation-gpt2/checkpoint/best_model.ckpt \
    --baseline_csv generated_reports/mimic-cxr-generated-reports-24-03-2025_18-07-41.csv \
    --out_dir /tmp/change_pilot/rerank
"""
import argparse
import json
import os
import re
import sys

import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import GPT2TokenizerFast, AutoImageProcessor
from transformers.modeling_outputs import BaseModelOutput

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from models.model_github import TrainLanguageModel  # noqa: E402
from tools.dataset_github import FinetuneDataset, FinetuneCollateFn  # noqa: E402
from tools.change_utils import CheXbertBatchLabeler  # noqa: E402
from tools.metrics.metrics import compute_all_scores  # noqa: E402


class DummyLogger:
    def info(self, *args, **kwargs):
        pass


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ann_path", default="/tmp/change_pilot/pilot_ann.json")
    p.add_argument("--split", default="test")
    p.add_argument("--ckpt_path", default="checkpoints/priorrg/mimic-cxr/report-generation-gpt2/checkpoint/best_model.ckpt")
    p.add_argument("--ckpt_zoo_dir", default="checkpoints")
    p.add_argument("--images_dir", default="/srv/datasets/mimic_cxr/images")
    p.add_argument("--view_position_dict", default="data/mimic_cxr/view-positions-dict-mimic.json")
    p.add_argument("--baseline_csv", default="generated_reports/mimic-cxr-generated-reports-24-03-2025_18-07-41.csv")
    p.add_argument("--out_dir", default="/tmp/change_pilot/rerank")
    p.add_argument("--num_candidates", type=int, default=4)
    p.add_argument("--num_beams", type=int, default=4)
    p.add_argument("--max_length", type=int, default=100)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--num_workers", type=int, default=6)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--skip_metrics", action="store_true")
    p.add_argument("--prior_report_path", default=None,
                   help="optional JSON map sample_id -> prior report text (CFRR)")
    p.add_argument("--prior_report_mode", default="context",
                   choices=["context", "prefix", "none"],
                   help="context: prior report in clinical context; prefix: decoder prefix; "
                        "none: do not use prior report text (LRAPO)")
    p.add_argument("--prior_prefix_max_length", type=int, default=150)
    p.add_argument("--lora_path", default=None,
                   help="optional PEFT LoRA adapter for the GPT-2 decoder (LRAPO)")
    p.add_argument("--device", default="cuda")
    return p.parse_args()


def build_model(args):
    ckpt_dir = args.ckpt_zoo_dir
    model_args = {
        "device": "cuda",
        "ann_path": args.ann_path,
        "images_dir": args.images_dir,
        "rad_dino_path": os.path.join(ckpt_dir, "microsoft", "rad-dino"),
        "cxr_bert_path": os.path.join(ckpt_dir, "microsoft", "BiomedVLP-CXR-BERT-specialized"),
        "distilgpt2_path": os.path.join(ckpt_dir, "distilbert", "distilgpt2"),
        "view_position_dict": args.view_position_dict,
        "hidden_size": 768,
        "temporal_fusion_num_blocks": 3,
        "perceiver_num_blocks": 3,
        "num_heads": 8,
        "num_latents": 128,
        "text_encoder_num_blocks": 6,
        "max_length": args.max_length,
        "encoder_max_length": 300,
        "num_beams": args.num_beams,
        "project_name": args.out_dir,
        "use_change_branch": False,
        "prior_report_path": args.prior_report_path,
        "prior_report_mode": args.prior_report_mode,
        "prior_prefix_max_length": args.prior_prefix_max_length,
        "prior_prefix_dropout": 0.0,
        "chexbert_path": os.path.join(ckpt_dir, "chexbert.pth"),
        "bert_path": os.path.join(ckpt_dir, "google-bert", "bert-base-uncased"),
        "radgraph_path": os.path.join(ckpt_dir, "radgraph"),
        "monitor_metric": "RCB",
        "monitor_mode": "max",
    }

    tokenizer = GPT2TokenizerFast.from_pretrained(model_args["distilgpt2_path"])
    tokenizer.add_special_tokens({"pad_token": "[PAD]", "sep_token": "[SEP]", "cls_token": "[CLS]"})
    tokenizer.add_tokens(["[INDICATION]", "[HISTORY]", "[Similar Cases]", "[FINDINGS]"])

    model = TrainLanguageModel(model_args, tokenizer, DummyLogger())
    ckpt = torch.load(args.ckpt_path, map_location="cpu")
    state = ckpt["state_dict"]
    current = model.state_dict()
    valid = {k: v for k, v in state.items() if k in current and v.shape == current[k].shape}
    current.update(valid)
    model.load_state_dict(current)
    if args.lora_path:
        from peft import PeftModel
        decoder = model.text_decoder.encoder_decoder.decoder
        decoder = PeftModel.from_pretrained(decoder, args.lora_path)
        model.text_decoder.encoder_decoder.decoder = decoder
        print(f"loaded LoRA adapter: {args.lora_path}", flush=True)
    model.to(args.device).eval()
    return model, tokenizer, model_args


def clean_report(text):
    text = re.sub(r'[^\x20-\x7E]', '', str(text).strip())
    text = re.sub(r'\[(HISTORY|INDICATION|SEP|PAD|CLS|Similar Cases|FINDINGS)\]\s*', '', text)
    return text.strip()


def move_batch(batch, device):
    batch["current_study"]["image"] = batch["current_study"]["image"].to(device)
    if batch["prior_study"] is not None:
        batch["prior_study"]["image"] = batch["prior_study"]["image"].to(device)
    return batch


@torch.no_grad()
def encode(model, batch):
    current = batch["current_study"]
    prior = batch["prior_study"]
    context = batch["clinical_context"]
    joint, spatio, _, _, _ = model.obtain_joint_visual_features_forward(current, prior)
    ctx = model.obtain_textual_features(context, spatio.device)
    context_latents = model.perceiver(ctx)
    spatio_latents = model.perceiver(spatio, latent=context_latents)
    joint_latents = model.perceiver(joint, latent=spatio_latents)
    enc = torch.cat([context_latents, spatio_latents, joint_latents], dim=1)
    return BaseModelOutput(last_hidden_state=enc)


@torch.no_grad()
def generate(model, tokenizer, encoder_outputs, num_beams, num_return_sequences, max_length):
    outputs = model.text_decoder.encoder_decoder.generate(
        max_length=max_length,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
        num_beams=num_beams,
        num_return_sequences=num_return_sequences,
        return_dict_in_generate=True,
        use_cache=True,
        encoder_outputs=encoder_outputs,
    )
    texts = tokenizer.batch_decode(outputs["sequences"], skip_special_tokens=True)
    return [clean_report(t) for t in texts]


def clinical_agreement(a, b):
    idx = [j for j in range(14) if a[j] in (1, 2) and b[j] in (1, 2)]
    if not idx:
        return 0.0
    return sum(a[j] == b[j] for j in idx) / len(idx)


def select_candidates(candidates, labels, num_candidates):
    selected = []
    scores_all = []
    for i, cand_texts in enumerate(candidates):
        cand_labels = labels[i * num_candidates:(i + 1) * num_candidates]
        n = len(cand_texts)
        scores = []
        for k in range(n):
            agree = [clinical_agreement(cand_labels[k], cand_labels[l]) for l in range(n) if l != k]
            scores.append(sum(agree) / max(1, len(agree)))
        best = max(range(n), key=lambda k: (scores[k], -abs(len(cand_texts[k]) - sum(len(t) for t in cand_texts) / n)))
        selected.append(cand_texts[best])
        scores_all.append(scores)
    return selected, scores_all


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    model, tokenizer, model_args = build_model(args)

    ds = FinetuneDataset(model_args, args.split, tokenizer)
    if args.limit:
        ds.examples = ds.examples[:args.limit]
    collate = FinetuneCollateFn(model_args, model.image_processor, tokenizer.sep_token)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, collate_fn=collate, drop_last=False)

    baseline_map = {}
    if args.baseline_csv:
        df = pd.read_csv(args.baseline_csv)
        baseline_map = dict(zip(df["dicom_id"].astype(str), df["generated_report"].astype(str)))

    rows = []
    all_candidates = []
    for batch_idx, batch in enumerate(loader):
        batch = move_batch(batch, args.device)
        enc = encode(model, batch)
        n = len(batch["image_ids"])
        if model.args.get("prior_report_mode") == "prefix":
            ids = model.generate(enc, prior_reports=batch.get("prior_reports"))
            texts = tokenizer.batch_decode(ids, skip_special_tokens=True)
            texts = [clean_report(t) for t in texts]
            cand = [[t] for t in texts]
        else:
            cand = generate(model, tokenizer, enc, args.num_beams, args.num_candidates, args.max_length)
            cand = [cand[i * args.num_candidates:(i + 1) * args.num_candidates] for i in range(n)]
        refs = model.obtain_reference_reports(batch["reference_report"])
        for i, image_id in enumerate(batch["image_ids"]):
            rows.append({
                "id": image_id,
                "reference_report": refs[i],
                "baseline_report": baseline_map.get(image_id, ""),
            })
            all_candidates.append(cand[i])
        print(f"batch {batch_idx + 1}/{len(loader)}", flush=True)

    # Free the generator before loading metric models.
    del model
    torch.cuda.empty_cache()

    labeler = CheXbertBatchLabeler(args.ckpt_zoo_dir, device=args.device, batch_size=64)
    flat = [t for cands in all_candidates for t in cands]
    labels = labeler.label(flat)
    selected, consensus_scores = select_candidates(all_candidates, labels, args.num_candidates)
    for i, row in enumerate(rows):
        row["selected_report"] = selected[i]
        row["candidate_scores"] = consensus_scores[i]
        row["candidates"] = all_candidates[i]

    pd.DataFrame(rows).to_json(os.path.join(args.out_dir, "rerank_details.jsonl"),
                               orient="records", lines=True, force_ascii=False)

    base_df = pd.DataFrame({
        "dicom_id": [r["id"] for r in rows],
        "reference_report": [r["reference_report"] for r in rows],
        "generated_report": [r["baseline_report"] for r in rows],
    })
    sel_df = pd.DataFrame({
        "dicom_id": [r["id"] for r in rows],
        "reference_report": [r["reference_report"] for r in rows],
        "generated_report": [r["selected_report"] for r in rows],
    })
    base_df.to_csv(os.path.join(args.out_dir, "baseline_reports.csv"), index=False)
    sel_df.to_csv(os.path.join(args.out_dir, "selected_reports.csv"), index=False)

    if args.skip_metrics:
        print("skip metric computation")
        return

    del labeler
    torch.cuda.empty_cache()

    metric_args = {
        "chexbert_path": os.path.join(args.ckpt_zoo_dir, "chexbert.pth"),
        "bert_path": os.path.join(args.ckpt_zoo_dir, "google-bert", "bert-base-uncased"),
        "radgraph_path": os.path.join(args.ckpt_zoo_dir, "radgraph"),
    }
    scores_base = compute_all_scores(base_df["reference_report"].tolist(),
                                     base_df["generated_report"].tolist(), metric_args)
    scores_sel = compute_all_scores(sel_df["reference_report"].tolist(),
                                    sel_df["generated_report"].tolist(), metric_args)

    result = {"baseline": scores_base, "consensus_rerank": scores_sel, "n": len(rows)}
    with open(os.path.join(args.out_dir, "scores.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    keys = ["Radgraph-partial", "Radgraph-simple", "Radgraph-complete",
            "chexbert_5_micro_f1", "chexbert_all_micro_f1",
            "BLEU_1", "BLEU_2", "BLEU_3", "BLEU_4", "METEOR", "ROUGE_L", "CIDEr"]
    lines = ["# Clinical-consensus rerank pilot", "",
             f"- samples: {len(rows)}",
             f"- candidates per sample: {args.num_candidates}",
             f"- baseline: {args.baseline_csv}",
             "",
             "| metric | baseline | rerank | diff |", "|---|---:|---:|---:|"]
    for k in keys:
        b = scores_base.get(k)
        s = scores_sel.get(k)
        if b is None or s is None:
            continue
        lines.append(f"| {k} | {b:.4f} | {s:.4f} | {s - b:+.4f} |")
    with open(os.path.join(args.out_dir, "README.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
