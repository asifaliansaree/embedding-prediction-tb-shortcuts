"""Step 1b: remove near-duplicate images (perceptual hash), within and across sources,
and save resized grayscale copies to processed/.

Writes: manifest_dedup.csv, dedup_log.csv, processed/<source>/<stem>.png
Run:  python src/dedup.py
"""
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from common import find_output, load_cfg, work_dir


def phash_bits(path):
    import imagehash
    h = imagehash.phash(Image.open(path).convert("L"))
    return h.hash.flatten().astype(np.float32)  # 64 bits


def near_pairs(bits, max_d, chunk=2048):
    """All pairs (i<j) whose Hamming distance <= max_d, via chunked matrix products."""
    B = bits
    Bn = 1.0 - B
    pairs = []
    for s in range(0, len(B), chunk):
        a = B[s:s + chunk]
        same = a @ B.T + (1.0 - a) @ Bn.T          # number of equal bits
        dist = B.shape[1] - same
        i, j = np.nonzero(dist <= max_d)
        i = i + s
        keep = i < j
        pairs += list(zip(i[keep], j[keep], dist[i[keep] - s, j[keep]]))
    return pairs


def groups_from_pairs(n, pairs):
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for i, j, _ in pairs:
        parent[find(i)] = find(j)
    return np.array([find(i) for i in range(n)])


def thumb(path, size=64):
    a = np.asarray(Image.open(path).convert("L").resize((size, size), Image.BILINEAR), dtype=np.float32).ravel()
    a = a - a.mean()
    return a / (np.linalg.norm(a) + 1e-8)


def verify_pairs(paths, pairs, min_corr):
    """pHash alone over-matches chest X-rays (they all look alike at 8x8), so every candidate
    pair must also have pixel correlation >= min_corr on 64x64 thumbnails to count as a duplicate."""
    need = sorted({i for i, j, _ in pairs} | {j for i, j, _ in pairs})
    th = {i: thumb(paths[i]) for i in tqdm(need, desc="verifying candidates")}
    return [(i, j, d) for i, j, d in pairs if float(th[i] @ th[j]) >= min_corr]


def dedup(df, bits, cfg):
    prio = {s: k for k, s in enumerate(cfg["dedup"]["source_priority"])}
    cand = near_pairs(bits, cfg["dedup"]["phash_max_hamming"])
    pairs = verify_pairs(df["path"].tolist(), cand, cfg["dedup"].get("min_pixel_corr", 0.97))
    print(f"{len(cand)} pHash candidate pairs, {len(pairs)} confirmed by pixel correlation")
    df = df.copy()
    df["group"] = groups_from_pairs(len(df), pairs)
    df["prio"] = df["source"].map(prio)
    # conflicting labels inside one duplicate group are worth reporting
    conflicts = df.groupby("group")["label"].nunique()
    df["label_conflict"] = df["group"].map(conflicts) > 1
    keep_idx = df.sort_values(["prio", "image_id"]).groupby("group").head(1).index
    df["kept"] = df.index.isin(keep_idx)
    return df, pairs


def main():
    cfg = load_cfg()
    df = pd.read_csv(find_output("manifest.csv"))
    cache = work_dir() / "phash_bits.npy"   # rerunning skips the 20-min hashing step
    try:   # also finds the cache inside an attached earlier version of this notebook
        old = np.load(find_output("phash_bits.npy"))
    except FileNotFoundError:
        old = None
    if old is not None and len(old) == len(df):
        bits = old
        np.save(cache, bits)
    else:
        bits = np.stack([phash_bits(p) for p in tqdm(df["path"], desc="hashing")])
        np.save(cache, bits)
    df, pairs = dedup(df, bits, cfg)

    out = work_dir()
    log = df[~df["kept"] | df["label_conflict"]]
    log.to_csv(out / "dedup_log.csv", index=False)
    print(f"{len(pairs)} near-duplicate pairs; removing {(~df['kept']).sum()} images; "
          f"{df['label_conflict'].sum()} images in groups with conflicting labels")
    print(log.groupby(["source", "kept"]).size())

    kept = df[df["kept"]].drop(columns=["group", "prio", "kept"])
    size = cfg["image_size"]
    new_paths = []
    for r in tqdm(kept.itertuples(), total=len(kept), desc="resizing"):
        dst = out / "processed" / r.source / (r.image_id.split("/", 1)[1] + ".png")
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            Image.open(r.path).convert("L").resize((size, size), Image.BILINEAR).save(dst)
        new_paths.append(str(dst.relative_to(out)))
    kept["proc_path"] = new_paths   # relative to work dir, so it survives Kaggle input mounting
    kept.to_csv(out / "manifest_dedup.csv", index=False)
    print("wrote manifest_dedup.csv with", len(kept), "images")


if __name__ == "__main__":
    main()
