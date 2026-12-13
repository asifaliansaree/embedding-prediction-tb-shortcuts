"""Load each frozen encoder behind one interface:
    enc = Encoder(name, cfg); pools, patches = enc(list_of_PIL_images)
pools:   {"main": (B, D), plus any extra_pools from config, e.g. "cls" or "last"}
         main = mean of patch tokens for ViTs (synopsis), global average pool for ResNet.
patches: (B, N, D) final-layer patch tokens for ViTs (None for ResNet), for heatmaps.
"""
import numpy as np
import torch


class Encoder:
    def __init__(self, name, cfg, device=None):
        spec = cfg["models"][name]
        if spec["id"] is None and name == "nepa_cxr":
            import nepa_utils
            spec = dict(spec, id=nepa_utils.find_cxr_checkpoint(cfg))
        if spec["id"] is None:
            raise SystemExit(f"models.{name}.id is empty in config.yaml: fill it in first")
        self.name, self.spec, self.cfg = name, spec, cfg
        self.extra = spec.get("extra_pools", [])
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        # fp16 on GPU, except models marked fp32 (NEPA: its between-image differences are small,
        # std ~5e-4 for the last token, too close to fp16 rounding)
        self.dtype = torch.float16 if self.device == "cuda" and not spec.get("fp32") else torch.float32
        lib = spec["lib"]
        if lib == "timm":
            import timm
            self.model = timm.create_model(spec["id"], pretrained=True, num_classes=0)
            dc = timm.data.resolve_data_config({}, model=self.model)
            tf = timm.data.create_transform(**dc)
            self.prep = lambda ims: torch.stack([tf(i.convert("RGB")) for i in ims])
        elif lib == "radjepa":
            # AIDElab-IITBombay/RadJEPA: custom code on the Hub (trust_remote_code). It wraps a timm ViT-B/14
            # (no CLS token) and its own forward returns only the pooled mean, so we call the inner timm
            # model's forward_features to also get the patch tokens. Normalisation is not stated by the
            # authors; ImageNet mean/std is assumed (I-JEPA default). If timm errors: pip install timm==1.0.24
            from torchvision import transforms as T
            from transformers import AutoModel
            self.model = AutoModel.from_pretrained(spec["id"], trust_remote_code=True)
            tf = T.Compose([T.Resize((224, 224)), T.ToTensor(),
                            T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])
            self.prep = lambda ims: torch.stack([tf(i.convert("L").convert("RGB")) for i in ims])
        elif lib == "nepa":
            import nepa_utils
            self.model = nepa_utils.load_nepa(spec["id"], cfg)
            self.prep = nepa_utils.preprocess
        else:
            from transformers import AutoImageProcessor, AutoModel
            # HF_TOKEN from Kaggle Secrets is picked up automatically if set in os.environ
            proc = AutoImageProcessor.from_pretrained(spec["id"])
            self.model = AutoModel.from_pretrained(spec["id"])
            kw = {}
            if spec.get("no_crop"):   # whole image, like the other encoders (DINOv2's centre crop cuts the edges)
                kw = dict(do_center_crop=False, size={"height": spec["input"], "width": spec["input"]})
            self.prep = lambda ims: proc(images=[i.convert("RGB") for i in ims], return_tensors="pt", **kw)["pixel_values"]
        self.model.to(self.device, self.dtype).eval()

    @property
    def attention_mode(self):
        if self.spec["lib"] == "nepa":
            return "causal" if getattr(self.model.config, "is_causal", True) else "bidirectional"
        return "n/a (CNN)" if self.spec["lib"] == "timm" else "bidirectional"

    @torch.no_grad()
    def __call__(self, images):
        x = self.prep(images).to(self.device, self.dtype)
        if self.spec["lib"] == "timm":
            return {"main": self.model(x).float().cpu().numpy()}, None
        if self.spec["lib"] == "radjepa":
            patches = self.model.model.forward_features(x).float()      # (B, 256, 768), final norm applied
            return {"main": patches.mean(1).cpu().numpy()}, patches.cpu().numpy().astype(np.float16)
        h = self.model(pixel_values=x).last_hidden_state.float()
        if self.spec["lib"] == "nepa":
            import nepa_utils
            pooled, patches = nepa_utils.pool(h)
            pools = {"main": pooled["mean"], **{k: pooled[k] for k in self.extra}}
        else:
            patches = h[:, -self._n_patches(x):]          # drop CLS / register tokens
            pools = {"main": patches.mean(1)}
            if "cls" in self.extra:
                pools["cls"] = h[:, 0]
        return ({k: v.cpu().numpy() for k, v in pools.items()},
                patches.cpu().numpy().astype(np.float16))

    def _n_patches(self, x):
        ps = self.model.config.patch_size
        return (x.shape[-2] // ps) * (x.shape[-1] // ps)
