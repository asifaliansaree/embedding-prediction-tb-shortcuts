"""Load each frozen encoder behind one interface:
    enc = Encoder(name, cfg); feats, patches = enc(list_of_PIL_images)
feats: (B, D) image embedding. patches: (B, N, D) patch tokens for ViTs (None for ResNet).
"""
import numpy as np
import torch


class Encoder:
    def __init__(self, name, cfg, device=None):
        spec = cfg["models"][name]
        if spec["id"] is None:
            raise SystemExit(f"models.{name}.id is empty in config.yaml: fill in the Hugging Face id first")
        self.name, self.spec = name, spec
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        if spec["lib"] == "timm":
            import timm
            self.model = timm.create_model(spec["id"], pretrained=True, num_classes=0)
            dc = timm.data.resolve_data_config({}, model=self.model)
            self.tf = timm.data.create_transform(**dc)
            self.prep = lambda ims: torch.stack([self.tf(i.convert("RGB")) for i in ims])
        else:
            from transformers import AutoImageProcessor, AutoModel
            # HF_TOKEN from Kaggle Secrets is picked up automatically if set in os.environ
            self.proc = AutoImageProcessor.from_pretrained(spec["id"])
            self.model = AutoModel.from_pretrained(spec["id"])
            self.prep = lambda ims: self.proc(images=[i.convert("RGB") for i in ims],
                                              return_tensors="pt")["pixel_values"]
        self.model.to(self.device, self.dtype).eval()

    @torch.no_grad()
    def __call__(self, images):
        x = self.prep(images).to(self.device, self.dtype)
        if self.spec["lib"] == "timm":
            return self.model(x).float().cpu().numpy(), None
        h = self.model(pixel_values=x).last_hidden_state.float()
        n_patch = self._n_patches(x)
        patches = h[:, -n_patch:]                      # drop CLS / register tokens
        if self.spec.get("pool") == "cls":
            feat = h[:, 0]
        else:
            feat = patches.mean(1)
        return feat.cpu().numpy(), patches.cpu().numpy().astype(np.float16)

    def _n_patches(self, x):
        ps = self.model.config.patch_size
        return (x.shape[-2] // ps) * (x.shape[-1] // ps)
