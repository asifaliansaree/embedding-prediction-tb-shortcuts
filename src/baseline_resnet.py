"""Student A, Fri 11 Dec: ResNet-50 fine-tuned end-to-end (the supervised baseline).
One LOHO fold, 3 seeds. Loss = binary cross-entropy (BCEWithLogits) with pos_weight for class balance.
The epoch is chosen on val AUROC; the threshold for sensitivity/specificity is chosen on val (Youden J).

Run (GPU):  python src/baseline_resnet.py --heldout shenzhen --epochs 8
Writes results/baseline_resnet50.csv and results/preds/baseline_resnet50_<fold>_s<seed>.csv
"""
import argparse
import copy

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import roc_auc_score
from torchvision import transforms as T
from tqdm import tqdm

from common import ROOT, data_path, load_cfg, seed_all, work_dir
from metrics import all_metrics, sens_spec, youden_threshold

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


class DS(torch.utils.data.Dataset):
    def __init__(self, df, tf):
        self.paths, self.y, self.tf = df.proc_path.tolist(), df.label.values.astype(np.float32), tf

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.tf(Image.open(data_path(self.paths[i])).convert("RGB")), self.y[i]


@torch.no_grad()
def predict(model, dl, dev):
    model.eval()
    out = []
    for x, _ in dl:
        with torch.autocast(dev, enabled=dev == "cuda"):
            out.append(torch.sigmoid(model(x.to(dev)).float().squeeze(1)).cpu())
    return torch.cat(out).numpy()


def run(df, col, seed, args, dev):
    seed_all(seed)
    train_tf = T.Compose([T.RandomResizedCrop(args.size, scale=(0.85, 1.0), ratio=(0.95, 1.05)),
                          T.RandomRotation(5), T.ColorJitter(0.1, 0.1), T.ToTensor(), T.Normalize(MEAN, STD)])
    eval_tf = T.Compose([T.Resize((args.size, args.size)), T.ToTensor(), T.Normalize(MEAN, STD)])
    parts = {k: df[df[col] == k] for k in ("train", "val", "test_id", "test_ood")}
    g = torch.Generator().manual_seed(seed)
    dl_tr = torch.utils.data.DataLoader(DS(parts["train"], train_tf), batch_size=args.bs, shuffle=True,
                                        num_workers=2, drop_last=True, generator=g)
    dls = {k: torch.utils.data.DataLoader(DS(v, eval_tf), batch_size=args.bs * 2, num_workers=2)
           for k, v in parts.items() if k != "train"}

    model = timm.create_model("resnet50.a1_in1k", pretrained=True, num_classes=1).to(dev)
    y = parts["train"].label.values
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((y == 0).sum() / max((y == 1).sum(), 1), device=dev))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.epochs * len(dl_tr), pct_start=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=dev == "cuda")
    best, best_state, log = -1, None, []
    for ep in range(args.epochs):
        model.train()
        for x, t in tqdm(dl_tr, desc=f"seed {seed} ep {ep}", leave=False):
            with torch.autocast(dev, enabled=dev == "cuda"):
                loss = loss_fn(model(x.to(dev)).squeeze(1), t.to(dev))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
        pv = predict(model, dls["val"], dev)
        auc = roc_auc_score(parts["val"].label, pv)
        log.append(auc)
        print(f"seed {seed} epoch {ep}: val AUROC {auc:.3f}")
        if auc > best:
            best, best_state = auc, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)

    pv = predict(model, dls["val"], dev)
    thr = youden_threshold(parts["val"].label.values, pv)
    row = dict(experiment="baseline_e2e", model="resnet50_finetuned", fold=col.replace("split_loho_", "heldout_"),
               seed=seed, best_val_auroc=best, best_epoch=int(np.argmax(log)), threshold=thr)
    preds = []
    for k in ("test_id", "test_ood"):
        p = predict(model, dls[k], dev)
        yk = parts[k].label.values
        row.update(all_metrics(yk, p, prefix=f"{k}_"))
        row.update(sens_spec(yk, p, thr, prefix=f"{k}_"))
        preds.append(pd.DataFrame(dict(image_id=parts[k].image_id.values, split=k, y=yk, p=p)))
    row["drop_auroc"] = row["test_id_auroc"] - row["test_ood_auroc"]
    d = work_dir() / "results" / "preds"
    d.mkdir(parents=True, exist_ok=True)
    pd.concat(preds).to_csv(d / f"baseline_resnet50_{row['fold']}_s{seed}.csv", index=False)
    if args.save_ckpt:
        torch.save(best_state, work_dir() / f"resnet50_{row['fold']}_s{seed}.pt")
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--heldout", default="shenzhen")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--save-ckpt", action="store_true")
    args = ap.parse_args()
    cfg = load_cfg()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    df = pd.read_csv(ROOT / "splits" / "splits.csv")
    col = f"split_loho_{args.heldout}"
    rows = [run(df, col, s, args, dev) for s in range(cfg["n_seeds"])]
    out = work_dir() / "results" / "baseline_resnet50.csv"
    r = pd.DataFrame(rows)
    r.to_csv(out, mode="a", header=not out.exists(), index=False)
    keep = [c for c in r.columns if c.endswith(("auroc", "sens", "spec", "ece"))]
    print(r[keep].agg(["mean", "std"]).T.round(3))


if __name__ == "__main__":
    main()
