"""Artifact annotation (Thu 10 – Fri 11 Dec).

1) python src/annotation.py sample [--n 1000 --overlap 100]
   Stratified sample (source × label) from the training sources. Writes
     annotations/sheet_A.csv, annotations/sheet_B.csv  (each = the shared 100 + its own half)
     annotation_images.zip                              (the sampled images, to label on your laptop)
   Labels are NOT shown in the sheets, so they can't bias you. Fill in 0/1 for the artifact
   columns and 1-3 for quality (1 = poor, 3 = good). Google Sheets works; export back to CSV.

2) python src/annotation.py kappa annotations/sheet_A.csv annotations/sheet_B.csv
   Cohen's kappa per column on the shared 100 (quadratic weights for quality) → annotations/kappa.md,
   and the merged data/annotations.csv (overlap: A's label, disagreements flagged).

3) python src/annotation.py human
   The sheets above were filled by an AI tool, so their kappa is not inter-rater agreement.
   Each student labels annotations/human_check/human_{A,B}_shared100.csv on their own (the 100
   shared images only, without looking at the AI labels). This writes annotations/human_check/agreement.md:
   human A vs human B (the reported kappa) and each human vs the AI labels.
"""
import argparse
import sys
import zipfile

import pandas as pd
from sklearn.metrics import cohen_kappa_score

from common import ROOT, data_path, load_cfg, work_dir
from datasheet import md

COLS = ["text_marker", "tubes_wires", "black_border", "rotated", "quality"]


def sample(n, overlap, seed):
    cfg = load_cfg()
    df = pd.read_csv(ROOT / "splits" / "splits.csv")
    df = df[df.source.isin(cfg["training_sources"])]
    frac = min(1.0, n / len(df))
    pick = df.groupby(["source", "label"]).sample(frac=frac, random_state=seed)
    pick = pick.sample(frac=1, random_state=seed).reset_index(drop=True)   # shuffle order
    shared = pick.iloc[:overlap]
    rest = pick.iloc[overlap:]
    halves = {"A": rest.iloc[: len(rest) // 2], "B": rest.iloc[len(rest) // 2:]}
    out = ROOT / "annotations"
    out.mkdir(exist_ok=True)
    for who, half in halves.items():
        sheet = pd.concat([shared.assign(shared=1), half.assign(shared=0)])
        sheet = sheet[["image_id", "source", "shared"]].sample(frac=1, random_state=seed + 1)
        for c in COLS:
            sheet[c] = ""
        sheet["notes"] = ""
        sheet.to_csv(out / f"sheet_{who}.csv", index=False)
        print(f"sheet_{who}.csv: {len(sheet)} images ({overlap} shared)")
    z = work_dir() / "annotation_images.zip"
    with zipfile.ZipFile(z, "w") as zf:
        for r in pick.itertuples():
            zf.write(data_path(r.proc_path), r.image_id.replace("/", "__") + ".png")
    print("wrote", z, "- download it from the notebook output; filenames are image_id with / → __")


def agreement(x, y):
    """kappa + raw agreement per column for two label tables indexed by image_id."""
    common = x.index.intersection(y.index)
    rows = []
    for c in COLS:
        u, v = x.loc[common, c], y.loc[common, c]
        ok = u.notna() & v.notna()
        rows.append(dict(column=c, n=int(ok.sum()),
                         kappa=round(cohen_kappa_score(u[ok].astype(int), v[ok].astype(int),
                                                       weights="quadratic" if c == "quality" else None), 3),
                         agreement=round(float((u[ok] == v[ok]).mean()), 3)))
    return pd.DataFrame(rows).set_index("column")


def human():
    d = ROOT / "annotations" / "human_check"
    ha, hb = (pd.read_csv(d / f"human_{w}_shared100.csv").set_index("image_id") for w in "AB")
    ai = pd.read_csv(ROOT / "annotations" / "sheet_A.csv").set_index("image_id")
    parts = [("Human A vs human B (inter-rater agreement)", agreement(ha, hb)),
             ("Human A vs AI labels", agreement(ha, ai)),
             ("Human B vs AI labels", agreement(hb, ai))]
    text = "# Agreement on the 100 shared images\n\nQuality uses quadratic-weighted kappa.\n"
    for title, t in parts:
        text += f"\n## {title}\n\n" + md(t) + "\n"
        print(title); print(t.to_string())
    (d / "agreement.md").write_text(text)
    print("wrote", d / "agreement.md")


def adjudicate():
    """List A/B conflicts on the shared 100 and write final labels.

    conflicts.csv has one row per (image, column) where A and B differ, with the AI label and a
    proposed value (majority of A, B, AI; median for quality). Fill the `final` column after
    discussing; blank `final` falls back to `proposed`. Rerun to rebuild final_shared100.csv.
    The raw human sheets are never changed.
    """
    d = ROOT / "annotations" / "human_check"
    ha, hb = (pd.read_csv(d / f"human_{w}_shared100.csv").set_index("image_id") for w in "AB")
    ai = pd.read_csv(ROOT / "annotations" / "sheet_A.csv").set_index("image_id").loc[ha.index]
    hb = hb.loc[ha.index]
    rows = []
    for c in COLS:
        for i in ha.index[ha[c] != hb[c]]:
            v = sorted([int(ha.at[i, c]), int(hb.at[i, c]), int(ai.at[i, c])])
            rows.append(dict(image_id=i, file=i.replace("/", "__", 1) + ".png", column=c,
                             A=int(ha.at[i, c]), B=int(hb.at[i, c]), AI=int(ai.at[i, c]),
                             proposed=v[1], final=""))
    new = pd.DataFrame(rows)
    path = d / "conflicts.csv"
    if path.exists():  # keep decisions already typed in; never silently drop one
        import shutil
        shutil.copy(path, d / "conflicts.bak.csv")
        old = pd.read_csv(path, dtype=str)
        old.columns = old.columns.str.strip().str.lower()
        old = old[old["final"].fillna("").str.strip() != ""]
        key = lambda f, c: (str(f).strip().replace("/", "__", 1).removesuffix(".png"), str(c).strip())
        typed = {key(r.file if "file" in old and pd.notna(r.file) else r.image_id, r.column): str(r.final).strip()
                 for r in old.itertuples()}
        new["final"] = [typed.pop(key(r.file.removesuffix(".png"), r.column), "") for r in new.itertuples()]
        if typed:
            raise SystemExit(f"{len(typed)} typed decisions match no conflict (IDs edited?), e.g. "
                             f"{list(typed)[:3]}. Nothing overwritten; backup in conflicts.bak.csv.")
    new.to_csv(path, index=False)
    final = ha[["source"] + COLS].copy()
    for r in new.itertuples():
        final.at[r.image_id, r.column] = int(r.final) if str(r.final).strip() not in ("", "<NA>") else r.proposed
    final.reset_index().to_csv(d / "final_shared100.csv", index=False)
    decided = sum(str(f).strip() not in ("", "<NA>") for f in new.final)
    print(new.groupby("column").size().to_string())
    print(f"wrote {path} ({len(new)} conflicts, {decided} decided by hand) and final_shared100.csv")


def kappa(path_a, path_b):
    a, b = pd.read_csv(path_a), pd.read_csv(path_b)
    sa, sb = a[a.shared == 1].set_index("image_id"), b[b.shared == 1].set_index("image_id")
    common = sa.index.intersection(sb.index)
    rows = []
    for c in COLS:
        x, y = sa.loc[common, c], sb.loc[common, c]
        ok = x.notna() & y.notna()
        k = cohen_kappa_score(x[ok].astype(int), y[ok].astype(int),
                              weights="quadratic" if c == "quality" else None)
        rows.append(dict(column=c, n=int(ok.sum()), kappa=round(k, 3),
                         agreement=round(float((x[ok] == y[ok]).mean()), 3),
                         prevalence_A=round(float(x[ok].mean()), 3)))
    k = pd.DataFrame(rows)
    note = ("\n\nRule of thumb: < 0.4 poor, 0.4–0.6 moderate, 0.6–0.8 substantial, > 0.8 almost perfect. "
            "Kappa is unstable when a column is very rare; report raw agreement too.\n")
    (ROOT / "annotations" / "kappa.md").write_text("# Inter-annotator agreement (shared images)\n\n"
                                                    + md(k.set_index("column")) + note)
    print(k.to_string(index=False))

    dis = (sa.loc[common, COLS] != sb.loc[common, COLS]).any(axis=1)
    merged = pd.concat([sa.loc[common].assign(disagree=dis.astype(int)).reset_index(),
                        a[a.shared == 0].assign(disagree=0), b[b.shared == 0].assign(disagree=0)])
    sp = pd.read_csv(ROOT / "splits" / "splits.csv")[["image_id", "label"]]
    merged = merged.merge(sp, on="image_id", how="left")
    (ROOT / "data").mkdir(exist_ok=True)
    merged[["image_id", "source", "label"] + COLS + ["disagree", "notes"]].to_csv(
        ROOT / "data" / "annotations.csv", index=False)
    print("wrote data/annotations.csv with", len(merged), "images;", int(dis.sum()), "shared disagreements")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["sample", "kappa", "human", "adjudicate"])
    ap.add_argument("files", nargs="*")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--overlap", type=int, default=100)
    a = ap.parse_args()
    if a.cmd == "sample":
        sample(a.n, a.overlap, load_cfg()["seed"])
    elif a.cmd == "human":
        human()
    elif a.cmd == "adjudicate":
        adjudicate()
    elif len(a.files) != 2:
        sys.exit("kappa needs two sheet paths")
    else:
        kappa(*a.files)
