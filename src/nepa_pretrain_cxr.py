"""Stretch S1 (only after a GO at the Wed 16 Dec sync): NEPA-CXR continued pretraining.

Step 1 (this script, CPU): export the UNLABELED training images of ONE LOHO fold as a Hugging Face
dataset on disk, in the layout NEPA's run_nepa.py reads (--dataset_name <dir> --load_from_disk True).
Only rows with split == "train" in split_loho_<heldout> are written; validation, test and every
held-out-hospital image are excluded, or the unseen-hospital result would be leaked.

    python src/nepa_pretrain_cxr.py export            # fold from config: nepa.heldout_for_cxr
    python src/nepa_pretrain_cxr.py command           # prints the training command (step 2)

Step 2 (GPU, in the cloned NEPA repo, transformers 4.56.2): run the printed command. It starts from
the ImageNet NEPA ViT-B weights and keeps NEPA's own objective (causal masking, next-embedding shift,
stop-gradient). Do not change the objective.
    Checked in run_nepa.py (9 Dec): --model_name_or_path loads ViTNepaForPreTraining.from_pretrained
    (so training continues from the ImageNet weights); --load_from_disk reads a DatasetDict and uses
    its "train" split and the "image" column. Not yet run end to end: do a 50-step trial first
    (add --max_steps 50) and confirm the loss starts low (pretrained) rather than at a random-init level.

Rules (synopsis): cap at ~8–10 Kaggle GPU hours, checkpoint every epoch, keep the loss curve,
stop early if the loss does not fall or features collapse (run check_models / extract sanity).
Afterwards set models.nepa_cxr.id in config.yaml to the checkpoint folder and evaluate on THIS fold only.
"""
import argparse

import pandas as pd

from common import ROOT, data_path, load_cfg, work_dir


def export(cfg):
    h = cfg["nepa"]["heldout_for_cxr"]
    df = pd.read_csv(ROOT / "splits" / "splits.csv")
    col = f"split_loho_{h}"
    train = df[df[col] == "train"]
    # leak guards
    assert (train.source != h).all(), "held-out hospital image in pretraining set"
    assert set(train[col]) == {"train"}
    assert not train.image_id.isin(df[df[col].isin(["val", "test_id", "test_ood"])].image_id).any()
    from datasets import Dataset, DatasetDict, Features, Image as HFImage
    paths = [str(data_path(p)) for p in train.proc_path]
    ds = DatasetDict({"train": Dataset.from_dict({"image": paths}, features=Features({"image": HFImage()}))})
    out = work_dir() / f"nepa_cxr_data_heldout_{h}"
    ds.save_to_disk(str(out))
    train[["image_id", "source"]].to_csv(out.with_suffix(".images.csv"), index=False)
    print(f"wrote {len(ds['train'])} training images (fold heldout_{h}; sources {sorted(train.source.unique())}) to {out}")


def command(cfg):
    h = cfg["nepa"]["heldout_for_cxr"]
    data = work_dir() / f"nepa_cxr_data_heldout_{h}"
    out = work_dir() / f"nepa_cxr_heldout_{h}"
    print(f"""# in the NEPA repo folder ({cfg['nepa']['repo_dir_kaggle']} on Kaggle), single GPU:
pip install -q transformers==4.56.2 datasets==3.6.0 accelerate evaluate
torchrun --nproc_per_node 1 run_nepa.py \\
  --model_name_or_path {cfg['models']['nepa']['id']} \\
  --config_name configs/pretrain/nepa-base-patch14-224 \\
  --image_processor_name configs/pretrain/nepa-base-patch14-224 \\
  --dataset_name {data} --load_from_disk True \\
  --do_train --train_val_split 0.0 --output_dir {out} \\
  --num_train_epochs 20 --per_device_train_batch_size 64 --gradient_accumulation_steps 4 \\
  --learning_rate 1e-4 --lr_scheduler_type cosine --warmup_ratio 0.05 --weight_decay 0.05 \\
  --optim adamw_torch --seed 0 --fp16 True \\
  --save_strategy epoch --logging_steps 20 --report_to none
# Lower lr than the from-scratch recipe (continued pretraining). fp16 on T4/P100 (no bf16).
# Watch the loss in the log; stop at the GPU-hour cap. Loss curve: {out}/trainer_state.json""")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["export", "command"])
    a = ap.parse_args()
    cfg = load_cfg()
    export(cfg) if a.cmd == "export" else command(cfg)
