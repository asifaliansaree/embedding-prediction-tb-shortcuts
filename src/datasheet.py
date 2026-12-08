"""Student A: write data/datasheet.md from the manifest and dedup outputs.
Counts are filled in automatically; origin / license / known issues are a table for you to finish by hand.
Run after dedup.py (and after make_splits.py to include split sizes):  python src/datasheet.py
"""
import pandas as pd

from common import ROOT, find_output

INFO = {
    "montgomery": ("USA (Montgomery County, MD)", "TODO", "small (138); has manual lung masks"),
    "shenzhen": ("China (Shenzhen No.3 Hospital)", "TODO", "TODO"),
    "tbx11k": ("China (multiple hospitals)", "TODO", "has healthy / sick-not-TB / TB; sick counted as label 0"),
    "kaggle_tb": ("mixed sources", "TODO", "TB and Normal from different sources → confounded; excluded from training"),
}


def counts(df):
    t = df.groupby(["source", "label"]).size().unstack(fill_value=0)
    t.columns = [{0: "not TB", 1: "TB"}[c] for c in t.columns]
    t["total"] = t.sum(axis=1)
    return t


def md(df):
    cols = [df.index.name or ""] + [str(c) for c in df.columns]
    rows = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    rows += ["| " + " | ".join([str(i)] + [str(v) for v in r]) + " |" for i, r in zip(df.index, df.values)]
    return "\n".join(rows)


def main():
    raw = pd.read_csv(find_output("manifest.csv"))
    kept = pd.read_csv(find_output("manifest_dedup.csv"))
    log = pd.read_csv(find_output("dedup_log.csv"))
    before, after = counts(raw), counts(kept)
    removed = (before["total"] - after["total"].reindex(before.index, fill_value=0)).rename("duplicates removed")
    conflicts = log[log["label_conflict"]].groupby("source").size().rename("in label-conflict groups")

    info = pd.DataFrame(INFO, index=["origin", "license", "known issues"]).T
    info.index.name = "source"
    out = ["# Datasheet", "", "## Sources (fill in the TODOs)", "", md(info), "",
           "## Counts before de-duplication", "", md(before), "",
           "## Counts after de-duplication", "", md(after), "",
           "## De-duplication", "",
           f"pHash, Hamming distance ≤ 4. Removed {int(removed.sum())} images in total.", "",
           md(pd.concat([removed, conflicts], axis=1).fillna(0).astype(int)), ""]
    tb = raw[raw.source == "tbx11k"]
    if len(tb):
        out += ["## TBX11K subclasses", "", md(tb.groupby("subclass").size().to_frame("n")), ""]
    try:
        sp = pd.read_csv(ROOT / "splits" / "splits.csv")
        for c in [c for c in sp.columns if c.startswith("split_")]:
            out += [f"## {c}", "", md(pd.crosstab(sp["source"], sp[c])), ""]
    except FileNotFoundError:
        pass
    (ROOT / "data").mkdir(exist_ok=True)
    (ROOT / "data" / "datasheet.md").write_text("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()
