#!/usr/bin/env python
"""LRAPO pilot: Longitudinal Reportability-Aware Preference Optimization.

L-only variant: for each train sample with a prior report, the preferred
response is the current reference report and the dispreferred response is the
prior report.  Input is current/prior images + clinical context only (no prior
report text at inference).

The encoder/vision tower is frozen.  LoRA is applied to the GPT-2 decoder
(c_attn / c_proj / q_attn); the reference policy is the same model with the
adapter disabled.  This directly tests whether the model can learn
"current evidence over prior text" without copy-forward's lexical collapse.

Usage:
  python local/tools/train_lrapo.py \
    --ann_path data/mimic_cxr/cfrr_pilot_ann.json \
    --prior_report_path data/mimic_cxr/cfrr_pilot_prior_map.json \
    --ckpt_path checkpoints/priorrg/mimic-cxr/report-generation-gpt2/checkpoint/best_model.ckpt \
    --out_dir experiments/mimic_cxr/LRAPO/l_only_20k \
    --epochs 1 --batch_size 2 --grad_accum 8 --lr 1e-4
"""
import argparse
import json
import os
import re
import sys
from contextlib import nullcontext

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import GPT2TokenizerFast

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
sys.path.insert(0, os.path.abspath(os.path.join(SCRIPT_DIR, "..")))

from models.model_github import TrainLanguageModel  # noqa: E402
from tools.dataset_github import FinetuneDataset, FinetuneCollateFn  # noqa: E402
from peft import LoraConfig, get_peft_model  # noqa: E402


class DummyLogger:
    def info(self, *args, **kwargs):
        pass


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ann_path", default="data/mimic_cxr/cfrr_pilot_ann.json")
    p.add_argument("--prior_report_path", default="data/mimic_cxr/cfrr_pilot_prior_map.json")
    p.add_argument("--pairs_jsonl", default=None,
                   help="controlled preference pairs (id, preferred, dispreferred)")
    p.add_argument("--sft_weight", type=float, default=0.0,
                   help="SFT anchor weight on the preferred report")
    p.add_argument("--ckpt_path",
                   default="checkpoints/priorrg/mimic-cxr/report-generation-gpt2/checkpoint/best_model.ckpt")
    p.add_argument("--ckpt_zoo_dir", default="checkpoints")
    p.add_argument("--images_dir", default="/srv/datasets/mimic_cxr/images")
    p.add_argument("--view_position_dict", default="data/mimic_cxr/view-positions-dict-mimic.json")
    p.add_argument("--out_dir", default="experiments/mimic_cxr/LRAPO/l_only_20k")
    p.add_argument("--split", default="train")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--batch_size", type=int, default=2)
    p.add_argument("--grad_accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--beta", type=float, default=0.1)
    p.add_argument("--max_length", type=int, default=100)
    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--lora_alpha", type=int, default=32)
    p.add_argument("--lora_dropout", type=float, default=0.05)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--log_every", type=int, default=50)
    p.add_argument("--seed", type=int, default=9233)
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
        "num_beams": 3,
        "project_name": args.out_dir,
        "use_change_branch": False,
        "prior_report_path": args.prior_report_path,
        "prior_report_mode": "none",  # do not put prior text in the context
        "prior_prefix_max_length": 150,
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
    ckpt = torch.load(args.ckpt_path, map_location="cpu", weights_only=False)
    state = ckpt["state_dict"]
    current = model.state_dict()
    valid = {k: v for k, v in state.items() if k in current and v.shape == current[k].shape}
    current.update(valid)
    model.load_state_dict(current)
    model.to(args.device)
    return model, tokenizer, model_args


def norm_text(s):
    return " ".join(re.findall(r"[a-z]+", str(s).lower()))


def encode(model, batch):
    current = batch["current_study"]
    prior = batch["prior_study"]
    with torch.no_grad():
        joint, spatio, _, _, _ = model.obtain_joint_visual_features_forward(current, prior)
        ctx = model.obtain_textual_features(batch["clinical_context"], spatio.device)
        context_latents = model.perceiver(ctx)
        spatio_latents = model.perceiver(spatio, latent=context_latents)
        joint_latents = model.perceiver(joint, latent=spatio_latents)
        enc = torch.cat([context_latents, spatio_latents, joint_latents], dim=1)
    return enc


def seq_logp(model, decoder, enc, texts, use_reference=False):
    inputs = model.tokenization(texts, device=enc.device, max_length=model.args["max_length"])
    dec_ids, dec_attn, labels = model.obtain_decoder_input_ids(inputs)
    if use_reference:
        decoder.eval()
        ctx = decoder.disable_adapter()
    else:
        ctx = nullcontext()
    try:
        with ctx:
            out = decoder(
                input_ids=dec_ids,
                attention_mask=dec_attn,
                encoder_hidden_states=enc,
                return_dict=True,
            )
            logits = out.logits
            logp = F.log_softmax(logits.float(), dim=-1)
            gather = logp.gather(-1, labels.clamp(min=0).unsqueeze(-1)).squeeze(-1)
            mask = (labels != -100).float()
            token_logp = (gather * mask).sum(-1)
            mean_logp = token_logp / mask.sum(-1).clamp(min=1.0)
            return token_logp, mean_logp
    finally:
        if use_reference:
            decoder.train()


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    model, tokenizer, model_args = build_model(args)

    decoder = model.text_decoder.encoder_decoder.decoder
    for p in model.parameters():
        p.requires_grad = False
    lora_cfg = LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
        bias="none", target_modules=["c_attn", "c_proj", "q_attn"],
    )
    decoder = get_peft_model(decoder, lora_cfg)
    model.text_decoder.encoder_decoder.decoder = decoder
    decoder.print_trainable_parameters()

    ds = FinetuneDataset(model_args, args.split, tokenizer)
    bos, eos = tokenizer.bos_token, tokenizer.eos_token
    pair_map = {}
    if args.pairs_jsonl:
        with open(args.pairs_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                pair_map[r["id"]] = r["dispreferred"]
        print(f"controlled pairs loaded: {len(pair_map)}", flush=True)
    examples = []
    for ex in ds.examples:
        if pair_map and ex["id"] not in pair_map:
            continue
        prior = str(ex["knowledge"].get("prior_report", "")).strip()
        if not pair_map and not prior:
            continue
        cur = str(ex["ref_report"]).replace(bos, "").replace(eos, "").strip()
        if not pair_map and norm_text(prior) == norm_text(cur):
            continue
        examples.append(ex)
    ds.examples = examples
    if args.limit:
        ds.examples = ds.examples[:args.limit]
    print(f"LRAPO L-only pairs: {len(ds.examples)}", flush=True)

    collate = FinetuneCollateFn(model_args, model.image_processor, tokenizer.sep_token)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                        num_workers=args.num_workers, collate_fn=collate, drop_last=True)
    params = [p for p in decoder.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr)
    model.eval()
    decoder.train()

    step = 0
    optimizer.zero_grad()
    for epoch in range(args.epochs):
        for it, batch in enumerate(loader):
            batch["current_study"]["image"] = batch["current_study"]["image"].to(args.device)
            if batch["prior_study"] is not None:
                batch["prior_study"]["image"] = batch["prior_study"]["image"].to(args.device)
            enc = encode(model, batch)
            ref_texts = batch["reference_report"]
            if pair_map:
                dispref_texts = [f"{bos} {pair_map[i]} {eos}" for i in batch["image_ids"]]
            else:
                dispref_texts = [f"{bos} {p} {eos}" for p in batch["prior_reports"]]
            lp_w_sum, lp_w_mean = seq_logp(model, decoder, enc, ref_texts, use_reference=False)
            lp_l_sum, _ = seq_logp(model, decoder, enc, dispref_texts, use_reference=False)
            with torch.no_grad():
                lr_w_sum, _ = seq_logp(model, decoder, enc, ref_texts, use_reference=True)
                lr_l_sum, _ = seq_logp(model, decoder, enc, dispref_texts, use_reference=True)
            logits_diff = (lp_w_sum - lr_w_sum) - (lp_l_sum - lr_l_sum)
            dpo_loss = -F.logsigmoid(args.beta * logits_diff).mean()
            if args.sft_weight > 0:
                sft_loss = -lp_w_mean.mean()
                loss = dpo_loss + args.sft_weight * sft_loss
            else:
                sft_loss = torch.zeros((), device=enc.device)
                loss = dpo_loss
            (loss / args.grad_accum).backward()
            if (it + 1) % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                optimizer.step()
                optimizer.zero_grad()
                step += 1
                if step % args.log_every == 0:
                    print(f"epoch {epoch} step {step} loss {loss.item():.4f} "
                          f"dpo {dpo_loss.item():.4f} sft {sft_loss.item():.4f} "
                          f"margin {logits_diff.mean().item():.4f}", flush=True)
        print(f"epoch {epoch} done; loss {loss.item():.4f}", flush=True)

    decoder.save_pretrained(os.path.join(args.out_dir, "lora"))
    with open(os.path.join(args.out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args), f, ensure_ascii=False, indent=2)
    print("saved", os.path.join(args.out_dir, "lora"))


if __name__ == "__main__":
    main()
