"""E5 ablation: frozen vs partly fine-tuned. Does fine-tuning the last blocks remove or add shortcuts?

Unfreezes the last K transformer blocks (+ final norm) of RAD-DINO / RadJEPA and trains them with a linear
head on the mean of the patch tokens (same pooling as the frozen probes). BCE loss with pos_weight =
#not-TB / #TB (the class balance the probes use). AdamW: lr 1e-5 for the blocks, 1e-3 for the head.
The epoch with the best validation AUROC is kept. No augmentation (same images as the frozen probes).

Two settings, each compared with the frozen linear probe on the same split:
  e1  fold held-out Shenzhen (split_loho_shenzhen): seen- vs unseen-hospital AUROC  (compare exp1)
  e3  shortcut trap on split_indist, marker on p = 0.9 of TB training images; test aligned / flipped / clean
      -> shortcut gap = AUROC(aligned) - AUROC(flipped)                            (compare exp3)

Writes results/finetune.csv (one row per model x setting x seed), results/preds/finetune_e1_<model>_s<seed>.csv
Run (GPU):  python src/finetune.py --models raddino radjepa --settings e1 e3 --seeds 3 --epochs 3
"""
import argparse
import copy
import time

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score

from common import ROOT, data_path, load_cfg, seed_all, work_dir
from markers import add_marker
from metrics import all_metrics


# ---------- the encoder's blocks and tokens ----------
def parts(enc):
    """(list of transformer blocks, final norm) for the supported encoders."""
    lib = enc.spec["lib"]
    if lib == "radjepa":
        vit = enc.model.model
        return list(vit.blocks), vit.norm
    if lib == "hf":                                   # RAD-DINO / DINOv2 (Dinov2Model)
        return list(enc.model.encoder.layer), enc.model.layernorm
    raise SystemExit(f"fine-tuning not set up for lib {lib}")


def tokens(enc, x):
    if enc.spec["lib"] == "radjepa":
        return enc.model.model.forward_features(x)
    h = enc.model(pixel_values=x).last_hidden_state
    n = (x.shape[-2] // enc.model.config.patch_size) * (x.shape[-1] // enc.model.config.patch_size)
    return h[:, -n:]


class Tuned(torch.nn.Module):
    def __init__(self, enc, k):
        super().__init__()
        self.enc = enc
        self.backbone = enc.model            # registered, so its trainable weights are saved/restored
        blocks, norm = parts(enc)
        for p in enc.model.parameters():
            p.requires_grad_(False)
        self.trainable = [p for b in blocks[-k:] for p in b.parameters()] + list(norm.parameters())
        for p in self.trainable:
            p.requires_grad_(True)
        dim = enc.model.model.embed_dim if enc.spec["lib"] == "radjepa" else enc.model.config.hidden_size
        self.head = torch.nn.Linear(dim, 1)

    def forward(self, x):
        return self.head(tokens(self.enc, x).float().mean(1)).squeeze(1)


# ---------- data ----------
class DS(torch.utils.data.Dataset):
    def __init__(self, df, mark, prep, marker_cfg):
        self.paths, self.y = df.proc_path.tolist(), df.label.values.astype(np.float32)
        self.mark, self.prep, self.m = np.asarray(mark, bool), prep, marker_cfg

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        img = Image.open(data_path(self.paths[i])).convert("L")
        if self.mark[i]:
            img = add_marker(img, self.m)
        return self.prep([img])[0], self.y[i]


WORKERS = 4   # DataLoader workers (Linux/Kaggle); 0 on macOS, which cannot pickle the encoders' preprocessing


def loader(df, mark, enc, cfg, bs, shuffle=False, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.utils.data.DataLoader(DS(df, mark, enc.prep, cfg["marker"]), batch_size=bs, shuffle=shuffle,
                                       num_workers=WORKERS, generator=g, drop_last=shuffle)


@torch.no_grad()
def predict(model, dl, dev):
    model.eval()
    out = []
    for x, _ in dl:
        with torch.autocast("cuda", enabled=dev == "cuda"):
            out.append(torch.sigmoid(model(x.to(dev)).float()).cpu())
    return torch.cat(out).numpy()


def train(model, dl_tr, dl_va, y_va, args, dev, pos_weight):
    opt = torch.optim.AdamW([{"params": model.trainable, "lr": args.lr_blocks},
                             {"params": model.head.parameters(), "lr": args.lr_head}], weight_decay=0.05)
    steps = args.epochs * len(dl_tr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[args.lr_blocks, args.lr_head], total_steps=steps,
                                                pct_start=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=dev == "cuda")
    lossf = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, device=dev))
    best, best_state, best_ep = -1, None, 0
    for ep in range(args.epochs):
        model.train()
        t0 = time.time()
        for x, y in dl_tr:
            with torch.autocast("cuda", enabled=dev == "cuda"):
                loss = lossf(model(x.to(dev)).float(), y.to(dev))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
        auc = roc_auc_score(y_va, predict(model, dl_va, dev))
        print(f"  epoch {ep + 1}/{args.epochs}: val AUROC {auc:.4f} ({time.time() - t0:.0f} s)", flush=True)
        if auc > best:   # keep only the trainable weights (small), not the whole encoder
            best, best_ep = auc, ep + 1
            best_state = {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}
    model.load_state_dict(best_state, strict=False)
    return best, best_ep


def build(name, cfg, k, dev):
    from models import Encoder
    enc = Encoder(name, cfg, device=dev)
    enc.model.float()              # fp32 master weights; autocast does fp16 compute
    return Tuned(enc, k).to(dev)


def run(name, setting, seed, args, cfg, df, dev, build_fn=build):
    seed_all(cfg["seed"] + seed)
    rng = np.random.default_rng(cfg["seed"] + seed)
    y = df.label.values
    model = build_fn(name, cfg, args.blocks, dev)
    bs = args.batch
    row = dict(model=name, setting=setting, seed=seed, unfrozen_blocks=args.blocks, epochs=args.epochs)
    if setting == "e1":
        col = f"split_loho_{args.heldout}"
        tr, va = df[df[col] == "train"], df[df[col] == "val"]
        pw = float((tr.label == 0).sum() / max((tr.label == 1).sum(), 1))
        best, ep = train(model, loader(tr, np.zeros(len(tr)), model.enc, cfg, bs, True, seed),
                         loader(va, np.zeros(len(va)), model.enc, cfg, bs), va.label.values, args, dev, pw)
        row.update(fold=f"heldout_{args.heldout}", val_auroc=best, best_epoch=ep)
        preds = []
        for name_s in ("test_id", "test_ood"):
            te = df[df[col] == name_s]
            p = predict(model, loader(te, np.zeros(len(te)), model.enc, cfg, bs), dev)
            row.update(all_metrics(te.label.values, p, prefix=f"{name_s}_"))
            preds.append(pd.DataFrame(dict(image_id=te.image_id.values, split=name_s, y=te.label.values, p=p)))
        row["drop_auroc"] = row["test_id_auroc"] - row["test_ood_auroc"]
        d = work_dir() / "results" / "preds"
        d.mkdir(parents=True, exist_ok=True)
        pd.concat(preds).to_csv(d / f"finetune_e1_{name}_s{seed}.csv", index=False)
    else:   # e3 shortcut trap, same construction as experiments.build_trap
        s = df.split_indist.values
        tr, va, te = (np.flatnonzero(s == k) for k in ("train", "val", "test"))
        mark_tr = (y[tr] == 1) & (rng.random(len(tr)) < args.p)
        mark_va = (y[va] == 1) & (rng.random(len(va)) < args.p)
        pw = float((y[tr] == 0).sum() / max((y[tr] == 1).sum(), 1))
        best, ep = train(model, loader(df.iloc[tr], mark_tr, model.enc, cfg, bs, True, seed),
                         loader(df.iloc[va], mark_va, model.enc, cfg, bs), y[va], args, dev, pw)
        row.update(p=args.p, val_auroc=best, best_epoch=ep)
        for mode, mark in (("aligned", y[te] == 1), ("flipped", y[te] == 0), ("clean", np.zeros(len(te), bool))):
            p = predict(model, loader(df.iloc[te], mark, model.enc, cfg, bs), dev)
            row[f"auroc_{mode}"] = roc_auc_score(y[te], p)
        row["shortcut_gap"] = row["auroc_aligned"] - row["auroc_flipped"]
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    del model
    if dev == "cuda":
        torch.cuda.empty_cache()
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["raddino", "radjepa"])
    ap.add_argument("--settings", nargs="+", default=["e1", "e3"], choices=["e1", "e3"])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--blocks", type=int, default=2, help="number of last transformer blocks to unfreeze")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr-blocks", type=float, default=1e-5)
    ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--p", type=float, default=0.9, help="e3: share of TB training images with the marker")
    ap.add_argument("--heldout", default="shenzhen")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    global WORKERS
    WORKERS = args.workers
    cfg = load_cfg()
    df = pd.read_csv(ROOT / "splits" / "splits.csv")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = work_dir() / "results" / "finetune.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    for name in args.models:
        for setting in args.settings:
            for seed in range(args.seeds):
                print(f"== {name} {setting} seed {seed}", flush=True)
                row = run(name, setting, seed, args, cfg, df, dev)
                old = pd.read_csv(out) if out.exists() else pd.DataFrame()
                pd.concat([old, pd.DataFrame([row])], ignore_index=True).to_csv(out, index=False)   # saved after every run
    print("wrote", out)


if __name__ == "__main__":
    main()
