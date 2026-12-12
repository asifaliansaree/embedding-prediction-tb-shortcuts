"""Stretch S1: NEPA-CXR = NEPA ViT-B continued-pretrained on chest X-rays with NEPA's own objective.

Run all steps in ONE Kaggle notebook (GPU T4 x2, Internet ON), with tb-01-data attached
(and tb-02-gpu-a for the lung masks, needed only for the lungmask variant):

    pip install -q transformers==4.56.2 datasets==3.6.0 accelerate evaluate
    python src/nepa_pretrain_cxr.py export        # unlabeled TRAIN images of fold heldout_<h> -> HF dataset
    python src/nepa_pretrain_cxr.py train --trial # 30 steps: checks it runs and fits in memory
    python src/nepa_pretrain_cxr.py train         # full run (checkpoint each epoch, keeps the last only)
    python src/nepa_pretrain_cxr.py curve         # loss curve -> figures/nepa_cxr_loss.png
    python src/extract.py --model nepa_cxr --variant clean   (and marked, lungmask)

Leakage: only rows with split == "train" in split_loho_<h> (h = nepa.heldout_for_cxr, Shenzhen) are used.
No validation, test or held-out-hospital image is seen in pretraining. E1/E4 for nepa_cxr therefore run on
that fold only (experiments.py does this). E2/E3 use split_indist, whose val/test rows are also excluded.

Training uses the authors' run_nepa.py unchanged (causal masking, next-embedding shift, stop-gradient),
starting from the ImageNet weights (--model_name_or_path). Differences from their ImageNet recipe, for a
~5,900-image set on Kaggle GPUs: lr 1e-4 (continued, not from scratch), batch 256, fp16 (T4 has no bf16).
Features use the trained weights (model.safetensors), not the EMA copy the trainer also saves.
Rules (synopsis): cap at ~8-10 GPU hours, stop if the loss does not fall or features collapse
(extract.py runs the sanity check).
"""
import argparse
import json
import subprocess
import sys

import pandas as pd

from common import ROOT, data_path, load_cfg, work_dir


def paths(cfg):
    h = cfg["nepa"]["heldout_for_cxr"]
    return h, work_dir() / f"nepa_cxr_data_heldout_{h}", work_dir() / f"nepa_cxr_heldout_{h}"


def export(cfg):
    h, data, _ = paths(cfg)
    df = pd.read_csv(ROOT / "splits" / "splits.csv")
    col = f"split_loho_{h}"
    train = df[df[col] == "train"]
    # leak guards
    assert (train.source != h).all(), "held-out hospital image in pretraining set"
    assert not train.image_id.isin(df[df[col].isin(["val", "test_id", "test_ood"])].image_id).any()
    assert not train.image_id.isin(df[df["split_indist"].isin(["val", "test"])].image_id).any()
    from datasets import Dataset, DatasetDict, Features, Image as HFImage
    files = [str(data_path(p)) for p in train.proc_path]
    ds = DatasetDict({"train": Dataset.from_dict({"image": files}, features=Features({"image": HFImage()}))})
    ds.save_to_disk(str(data))
    train[["image_id", "source"]].to_csv(data.with_suffix(".images.csv"), index=False)
    print(f"wrote {len(ds['train'])} unlabeled training images (fold heldout_{h}; "
          f"sources {train.source.value_counts().to_dict()}) to {data}")


def train_cmd(cfg, data, out, ngpu, trial=False, epochs=30):
    per_dev, total = 64, 256
    accum = max(total // (per_dev * ngpu), 1)
    launch = ["torchrun", "--nproc_per_node", str(ngpu)] if ngpu > 1 else [sys.executable]
    cmd = launch + ["run_nepa.py",
           "--model_name_or_path", cfg["models"]["nepa"]["id"],
           "--config_name", "configs/pretrain/nepa-base-patch14-224",
           "--image_processor_name", "configs/pretrain/nepa-base-patch14-224",
           "--dataset_name", str(data), "--load_from_disk", "True",
           "--do_train", "--train_val_split", "0.0", "--output_dir", str(out), "--overwrite_output_dir",
           "--remove_unused_columns", "False",      # keep the "image" column for the transforms
           "--dataloader_drop_last", "True",
           "--per_device_train_batch_size", str(per_dev), "--gradient_accumulation_steps", str(accum),
           "--learning_rate", "1e-4", "--lr_scheduler_type", "cosine", "--warmup_ratio", "0.05",
           "--weight_decay", "0.05", "--adam_beta1", "0.9", "--adam_beta2", "0.95", "--optim", "adamw_torch",
           "--seed", "0", "--fp16", "True",
           "--dataloader_num_workers", "4", "--logging_steps", "5", "--report_to", "none",
           "--save_strategy", "epoch", "--save_total_limit", "1"]   # one ~1 GB checkpoint, not one per epoch
    cmd += ["--max_steps", "30"] if trial else ["--num_train_epochs", str(epochs)]
    if ngpu > 1:
        cmd += ["--ddp_find_unused_parameters", "False"]
    return cmd


def train(cfg, trial=False, epochs=30, gpus=1):
    """Default: ONE GPU, even on Kaggle's T4 x2 (the tested path). With 2 visible GPUs and plain python,
    the HF Trainer would silently switch to DataParallel, so we hide the second GPU. --gpus 2 uses torchrun."""
    import os
    import torch
    import nepa_utils
    repo = nepa_utils.ensure_repo(cfg)
    _, data, out = paths(cfg)
    if trial:
        out = out.with_name(out.name + "_trial")
    gpus = max(min(gpus, torch.cuda.device_count()), 1)
    env = dict(os.environ)
    if gpus == 1:
        env["CUDA_VISIBLE_DEVICES"] = "0"
    cmd = train_cmd(cfg, data, out, gpus, trial, epochs)
    print(f"running on {gpus} GPU(s) in", repo, ":\n", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=repo, check=True, env=env)
    print("saved to", out)


def curve(cfg):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _, _, out = paths(cfg)
    log = json.load(open(out / "trainer_state.json"))["log_history"]
    pts = [(r["step"], r["loss"]) for r in log if "loss" in r]
    if not pts:
        sys.exit("no loss values in trainer_state.json")
    (work_dir() / "results").mkdir(exist_ok=True)
    (work_dir() / "figures").mkdir(exist_ok=True)
    pd.DataFrame(pts, columns=["step", "loss"]).to_csv(work_dir() / "results" / "nepa_cxr_loss.csv", index=False)
    fig, ax = plt.subplots(figsize=(5, 3.2))
    ax.plot(*zip(*pts), color="#8c0000")
    ax.set(xlabel="optimiser step", ylabel="NEPA loss", title="NEPA-CXR continued pretraining")
    fig.tight_layout()
    fig.savefig(work_dir() / "figures" / "nepa_cxr_loss.png", dpi=150)
    print(f"loss {pts[0][1]:.4f} -> {pts[-1][1]:.4f} over {pts[-1][0]} steps; figure in figures/nepa_cxr_loss.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["export", "train", "curve"])
    ap.add_argument("--trial", action="store_true")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--gpus", type=int, default=1, help="2 = torchrun DDP on both T4s (untested)")
    a = ap.parse_args()
    cfg = load_cfg()
    {"export": lambda: export(cfg), "train": lambda: train(cfg, a.trial, a.epochs, a.gpus),
     "curve": lambda: curve(cfg)}[a.cmd]()
