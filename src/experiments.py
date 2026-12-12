"""Experiments 1-4 on saved features. CPU only, seconds per model.

  python src/experiments.py exp1 --models resnet50 dinov2 raddino   # TB detection, ID vs new hospital
  python src/experiments.py exp2 --models ...                       # hospital detector
  python src/experiments.py exp3 --models ...                       # shortcut trap (needs *_marked.npy)
  python src/experiments.py exp4 --models ...                       # INLP site removal
  python src/experiments.py exp3 --models ... --inlp                # trap after site removal
  python src/experiments.py exp1 --models raddino --variant lungmask   # lungs-only ablation
  python src/experiments.py exp1 --models raddino --label-frac 0.1     # 10%-labels ablation
  python src/experiments.py exp1 --models nepa --pooling last          # NEPA pooling ablation (also exp3)

Results are appended to <work>/results/<exp>.csv (one row per model x fold x seed);
summarise with pandas groupby(...).agg(["mean", "std"]).
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import ROOT, find_output, load_cfg, work_dir
from metrics import all_metrics, sens_spec, youden_threshold


# ---------- probes ----------
def make_probe(C):
    return make_pipeline(StandardScaler(), LogisticRegression(
        C=C, max_iter=5000, class_weight="balanced"))


def fit_tuned(Xtr, ytr, Xva, yva, C_grid):
    """Pick C on validation AUROC (never on test), refit on train."""
    best = max(C_grid, key=lambda C: roc_auc_score(yva, make_probe(C).fit(Xtr, ytr).predict_proba(Xva)[:, 1]))
    return make_probe(best).fit(Xtr, ytr), best


def subsample(idx, y, frac, rng):
    """Stratified subsample of row indices (a different one per seed)."""
    keep = []
    for c in np.unique(y[idx]):
        ci = idx[y[idx] == c]
        keep.append(rng.choice(ci, max(1, int(round(frac * len(ci)))), replace=False))
    return np.sort(np.concatenate(keep))


POOLING = "mean"   # set by --pooling; "last" = NEPA last-token ablation, "cls" = CLS token


def feat_name(model, variant):
    return f"{model}_{variant}" if POOLING == "mean" else f"{model}_{POOLING}_{variant}"


def load_feats(model, variant):
    return np.load(find_output(f"features/{feat_name(model, variant)}.npy"))


def save(rows, exp):
    out = work_dir() / "results"
    out.mkdir(exist_ok=True)
    df = pd.DataFrame(rows)
    df.insert(0, "experiment", exp)
    df.insert(2, "pooling", POOLING)
    f = out / f"{exp}.csv"
    df.to_csv(f, mode="a", header=not f.exists(), index=False)
    num = [c for c in df.columns if df[c].dtype.kind == "f"]
    keys = [c for c in ("model", "pooling", "variant", "fold", "p", "inlp_iters", "label_frac") if c in df]
    print(df.groupby(keys)[num].agg(["mean", "std"]).round(3).to_string())


# ---------- INLP ----------
def inlp(X, site, max_iter=15, stop_margin=0.05, seed=0):
    """Iterative nullspace projection. Returns list of projection matrices P_k (k = 0..iters),
    P_0 = I. Each step trains a linear site classifier on X @ P, adds its weight rows to the
    removed subspace, and P becomes the orthogonal projection onto the complement of that
    subspace: x' = (I - Q Q^T) x, the same as I - W^T (W W^T)^-1 W for one W."""
    d = X.shape[1]
    chance = 1.0 / len(np.unique(site))
    removed = np.zeros((0, d))
    Ps = [np.eye(d)]
    for _ in range(max_iter):
        P = Ps[-1]
        clf = LogisticRegression(max_iter=3000, class_weight="balanced", random_state=seed).fit(X @ P, site)
        acc = balanced_accuracy_score(site, clf.predict(X @ P))
        if acc < chance + stop_margin:
            break
        removed = np.vstack([removed, clf.coef_])
        Q, s, _ = np.linalg.svd(removed.T, full_matrices=False)
        Q = Q[:, s > 1e-10 * s.max()]
        Ps.append(np.eye(d) - Q @ Q.T)
    return Ps


# ---------- experiments ----------
def folds_for(model, cfg):
    """NEPA-CXR was pretrained on the train images of one LOHO fold only (stretch S1). On the other fold
    its pretraining set includes that fold's held-out hospital, so it is evaluated on its own fold only."""
    if model.startswith("nepa_cxr"):
        return [cfg["nepa"]["heldout_for_cxr"]]
    return cfg["heldout_hospitals"]



def exp1(model, cfg, df, variant="clean", label_frac=1.0):
    X, y = load_feats(model, variant), df["label"].values
    rows = []
    for h in folds_for(model, cfg):
        s = df[f"split_loho_{h}"].values
        for seed in range(cfg["n_seeds"]):
            rng = np.random.default_rng(cfg["seed"] + seed)
            tr = subsample(np.flatnonzero(s == "train"), y, cfg["probe"]["train_subsample"] * label_frac, rng)
            va = np.flatnonzero(s == "val")
            clf, C = fit_tuned(X[tr], y[tr], X[va], y[va], cfg["probe"]["C_grid"])
            r = dict(model=model, variant=variant, fold=f"heldout_{h}", seed=seed, C=C, label_frac=label_frac)
            thr = youden_threshold(y[va], clf.predict_proba(X[va])[:, 1])
            preds = []
            for name in ("test_id", "test_ood"):
                te = np.flatnonzero(s == name)
                p = clf.predict_proba(X[te])[:, 1]
                r.update(all_metrics(y[te], p, prefix=f"{name}_"))
                r.update(sens_spec(y[te], p, thr, prefix=f"{name}_"))
                preds.append(pd.DataFrame(dict(image_id=df.image_id.values[te], split=name, y=y[te], p=p)))
            r["drop_auroc"] = r["test_id_auroc"] - r["test_ood_auroc"]
            rows.append(r)
            d = work_dir() / "results" / "preds"
            d.mkdir(parents=True, exist_ok=True)
            pd.concat(preds).to_csv(d / f"exp1_{feat_name(model, variant)}_lf{label_frac}_heldout_{h}_s{seed}.csv", index=False)
    return rows


def exp2(model, cfg, df, variant="clean"):
    """Hospital detector. 'normals_only' removes the TB confound entirely: it can't be detecting TB."""
    X, s = load_feats(model, variant), df["split_indist"].values
    rows = []
    for subset in ("normals_only", "all_images"):
        keep = (df["label"].values == 0) if subset == "normals_only" else np.ones(len(df), bool)
        tr, te = np.flatnonzero((s == "train") & keep), np.flatnonzero((s == "test") & keep)
        site = df["source"].values
        for seed in range(cfg["n_seeds"]):
            rng = np.random.default_rng(cfg["seed"] + seed)
            tr_s = subsample(tr, site, cfg["probe"]["train_subsample"], rng)
            clf = make_probe(1.0).fit(X[tr_s], site[tr_s])
            rows.append(dict(model=model, variant=subset, seed=seed,
                             site_bal_acc=balanced_accuracy_score(site[te], clf.predict(X[te])),
                             chance=1 / len(np.unique(site[tr]))))
    return rows


def build_trap(Xc, Xm, y, idx, mode, p, rng):
    """Features for rows idx: marked version on TB (aligned/train) or on normals (flipped)."""
    X = Xc[idx].copy()
    if mode == "train":
        mark = (y[idx] == 1) & (rng.random(len(idx)) < p)
    elif mode == "aligned":
        mark = y[idx] == 1
    elif mode == "flipped":
        mark = y[idx] == 0
    X[mark] = Xm[idx][mark]
    return X


def exp3(model, cfg, df, tag="", use_inlp=False):
    Xc, Xm = load_feats(model, "clean"), load_feats(model, "marked" + tag)
    y, s = df["label"].values, df["split_indist"].values
    tr, va, te = (np.flatnonzero(s == k) for k in ("train", "val", "test"))
    if use_inlp:   # does removing hospital directions also shrink the trap gap?
        sc = StandardScaler().fit(Xc[tr])
        fit_rows = tr[y[tr] == 0]
        P = inlp(sc.transform(Xc)[fit_rows], df["source"].values[fit_rows],
                 cfg["inlp"]["max_iter"], cfg["inlp"]["stop_margin"])[-1]
        Xc, Xm = sc.transform(Xc) @ P, sc.transform(Xm) @ P
    rows = []
    for p in cfg["trap_p"]:
        for seed in range(cfg["n_seeds"]):
            rng = np.random.default_rng(cfg["seed"] + seed)
            trs = subsample(tr, y, cfg["probe"]["train_subsample"], rng)
            clf, C = fit_tuned(build_trap(Xc, Xm, y, trs, "train", p, rng), y[trs],
                               build_trap(Xc, Xm, y, va, "train", p, rng), y[va], cfg["probe"]["C_grid"])
            auc = {m: roc_auc_score(y[te], clf.predict_proba(build_trap(Xc, Xm, y, te, m, p, rng))[:, 1])
                   for m in ("aligned", "flipped")}
            auc["clean"] = roc_auc_score(y[te], clf.predict_proba(Xc[te])[:, 1])
            rows.append(dict(model=model, variant=("inlp" if use_inlp else "clean") + tag, p=p, seed=seed,
                             auroc_aligned=auc["aligned"], auroc_flipped=auc["flipped"],
                             auroc_clean=auc["clean"], shortcut_gap=auc["aligned"] - auc["flipped"]))
    return rows


def exp4(model, cfg, df, variant="clean"):
    """INLP per LOHO fold. P is fit on TRAIN NORMALS only (site labels must not carry TB).
    Records every iteration count, which gives the site-removal vs TB-signal trade-off curve."""
    X, y, site = load_feats(model, variant), df["label"].values, df["source"].values
    rows = []
    for h in folds_for(model, cfg):
        s = df[f"split_loho_{h}"].values
        tr, va = np.flatnonzero(s == "train"), np.flatnonzero(s == "val")
        sc = StandardScaler().fit(X[tr])
        Z = sc.transform(X)
        fit_rows = tr[y[tr] == 0]
        Ps = inlp(Z[fit_rows], site[fit_rows], cfg["inlp"]["max_iter"], cfg["inlp"]["stop_margin"])
        te_id_norm = np.flatnonzero((s == "test_id") & (y == 0))
        for k, P in enumerate(Ps):
            ZP = Z @ P
            site_clf = make_probe(1.0).fit(ZP[fit_rows], site[fit_rows])
            site_acc = balanced_accuracy_score(site[te_id_norm], site_clf.predict(ZP[te_id_norm]))
            for seed in range(cfg["n_seeds"]):
                rng = np.random.default_rng(cfg["seed"] + seed)
                trs = subsample(tr, y, cfg["probe"]["train_subsample"], rng)
                clf, C = fit_tuned(ZP[trs], y[trs], ZP[va], y[va], cfg["probe"]["C_grid"])
                r = dict(model=model, variant=variant, fold=f"heldout_{h}", inlp_iters=k, seed=seed,
                         site_bal_acc=site_acc)
                for name in ("test_id", "test_ood"):
                    te = np.flatnonzero(s == name)
                    r[f"{name}_auroc"] = roc_auc_score(y[te], clf.predict_proba(ZP[te])[:, 1])
                rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exp", choices=["exp1", "exp2", "exp3", "exp4"])
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--variant", default="clean")
    ap.add_argument("--label-frac", type=float, default=1.0)
    ap.add_argument("--tag", default="", help="exp3: use features/<model>_marked<tag>.npy")
    ap.add_argument("--inlp", action="store_true", help="exp3: apply site removal first")
    ap.add_argument("--pooling", default="mean", choices=["mean", "last", "cls"],
                    help="which saved pooling to use (E5 NEPA pooling ablation: --pooling last)")
    a = ap.parse_args()
    global POOLING
    POOLING = a.pooling
    cfg = load_cfg()
    df = pd.read_csv(ROOT / "splits" / "splits.csv")
    rows = []
    for m in a.models:
        if a.exp == "exp1":
            rows += exp1(m, cfg, df, a.variant, a.label_frac)
        elif a.exp == "exp2":
            rows += exp2(m, cfg, df, a.variant)
        elif a.exp == "exp3":
            rows += exp3(m, cfg, df, a.tag, a.inlp)
        else:
            rows += exp4(m, cfg, df, a.variant)
    save(rows, a.exp)


if __name__ == "__main__":
    main()
