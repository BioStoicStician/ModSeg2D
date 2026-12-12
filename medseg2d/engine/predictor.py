import os
import numpy as np
from PIL import Image
from medseg2d.data.dataset import TestData, list_image_names
from medseg2d.models.registry import Model_Factory_Class


class Segmentation_Predictor_Class:
    """Runs batch inference using a saved MedSeg2D-ONN checkpoint."""

    def __init__(self, checkpoint_path, device=None):
        import torch

        self.checkpoint_path = os.path.abspath(os.path.expanduser(checkpoint_path))
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        ckpt = torch.load(self.checkpoint_path, map_location=self.device)
        self.config = ckpt["config"]
        self.model = Model_Factory_Class(
            model_to_load=self.config["model_to_load"],
            in_channels=self.config["in_channels"],
            out_channels=self.config["out_channels"],
            u_init_features=self.config["U_init_features"],
            q_order=self.config.get("q_order", 3),
            up_q_order=self.config.get("up_q_order", 1),
            out_q_order=self.config.get("out_q_order", 1),
            encoder_weights=None,
            decoder_attention=self.config.get("decoder_attention"),
        ).build(device=self.device, multi_gpu=False)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()

    def predict_directory(self, input_images_dir, output_masks_dir, threshold=None):
        import torch
        from torch.utils.data import DataLoader

        in_dir = os.path.abspath(os.path.expanduser(input_images_dir))
        out_dir = os.path.abspath(os.path.expanduser(output_masks_dir))
        os.makedirs(out_dir, exist_ok=True)

        img_names = list_image_names(in_dir)
        ds = TestData(
            root_dir=in_dir,
            images_path=".",
            img_names=img_names,
            h=self.config["Resize_h"],
            w=self.config["Resize_w"],
            mean=self.config["input_mean"],
            std=self.config["input_std"],
            in_channels=self.config["in_channels"],
            return_path=True,
            ONN=self.config["ONN"],
        )
        dl = DataLoader(ds, batch_size=int(self.config.get("batch_size", 8)), shuffle=False)
        seg_thresh = float(threshold if threshold is not None else self.config.get("seg_threshold", 0.5))
        saved = []

        with torch.no_grad():
            for data, fnames in dl:
                data = data.to(self.device)
                logits = self.model(data)
                if self.config["lossType"] == "CrossEntropy":
                    preds = torch.argmax(torch.softmax(logits, dim=1), dim=1)
                    scale = 255.0 / max(self.config["out_channels"] - 1, 1)
                else:
                    preds = (torch.sigmoid(logits) >= seg_thresh).long().squeeze(1)
                    scale = 255.0

                for i, fname in enumerate(fnames):
                    arr = (preds[i].cpu().numpy() * scale).astype(np.uint8)
                    out_path = os.path.join(out_dir, fname)
                    Image.fromarray(arr).save(out_path)
                    saved.append(out_path)

        print(f"[MedSeg2D-ONN] Saved {len(saved)} predicted mask(s) -> {out_dir}")
        return saved


class Cascaded_Segmentation_Pipeline_Class:
    """Two-stage cascaded segmentation for handling anatomical ambiguity (Hossain et al., Sensors 2023, Fig. 7 & Eq. 12).

    Stage 1 (Generalized Network, e.g. DenseNet201-UNet++) predicts an initial mask.
    If the predicted white foreground pixel count `k <= pixel_threshold` (default 750:
    small/constrained or null liver content), the slice is routed to Stage 2
    (Specialized Network, e.g. ResNet18-UNet) for refined prediction.
    """

    def __init__(self, generalized_ckpt, specialized_ckpt, pixel_threshold=750, device=None):
        self.generalized = Segmentation_Predictor_Class(generalized_ckpt, device=device)
        self.specialized = Segmentation_Predictor_Class(specialized_ckpt, device=device)
        self.pixel_threshold = int(pixel_threshold)

    def predict_directory(self, input_images_dir, output_masks_dir, temp_dir=None):
        import shutil

        in_dir = os.path.abspath(os.path.expanduser(input_images_dir))
        out_dir = os.path.abspath(os.path.expanduser(output_masks_dir))
        work_dir = os.path.abspath(os.path.expanduser(temp_dir)) if temp_dir else os.path.join(out_dir, "_cascaded_tmp")
        gen_dir = os.path.join(work_dir, "generalized_masks")
        routed_in_dir = os.path.join(work_dir, "routed_slices")
        spec_dir = os.path.join(work_dir, "specialized_masks")
        os.makedirs(routed_in_dir, exist_ok=True)
        os.makedirs(out_dir, exist_ok=True)

        # Stage 1: Generalized network prediction on all slices
        self.generalized.predict_directory(in_dir, gen_dir)

        routed_count = 0
        kept_count = 0
        for fname in list_image_names(in_dir):
            gen_mask_path = os.path.join(gen_dir, fname)
            mask_arr = np.array(Image.open(gen_mask_path).convert("L"))
            white_pixels_k = int(np.count_nonzero(mask_arr > 127))

            if white_pixels_k <= self.pixel_threshold:
                shutil.copy2(os.path.join(in_dir, fname), os.path.join(routed_in_dir, fname))
                routed_count += 1
            else:
                shutil.copy2(gen_mask_path, os.path.join(out_dir, fname))
                kept_count += 1

        # Stage 2: Specialized network prediction on constrained/null slices (k <= pixel_threshold)
        if routed_count > 0:
            self.specialized.predict_directory(routed_in_dir, spec_dir)
            for fname in list_image_names(spec_dir):
                shutil.copy2(os.path.join(spec_dir, fname), os.path.join(out_dir, fname))

        print(
            f"[MedSeg2D-ONN] Cascaded inference complete -> {out_dir} "
            f"(kept generalized: {kept_count}, routed to specialized [k <= {self.pixel_threshold}]: {routed_count})"
        )
        return {"output_dir": out_dir, "generalized_kept": kept_count, "specialized_routed": routed_count}
