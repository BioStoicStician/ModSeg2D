import os
import time
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from medseg2d.data.dataset import SegData, TestData, list_image_names
from medseg2d.engine.metrics import compute_batch_metrics_torch
from medseg2d.losses import get_loss_function
from medseg2d.models.registry import Model_Factory_Class


class Segmentation_Trainer_Class:
    """Modular k-fold PyTorch 2D medical image segmentation trainer (CNN, SMP, Self-ONN)."""

    def __init__(self, config_dict):
        self.config = dict(config_dict)
        self.data_dir = os.path.abspath(os.path.expanduser(self.config["data_dir"]))
        self.results_path = os.path.abspath(os.path.expanduser(self.config["results_path"]))
        self.model_name = self.config["model_name"]
        self.save_path = os.path.join(self.results_path, self.model_name)
        self.generated_masks_root = os.path.join(
            os.path.abspath(os.path.expanduser(self.config["generated_masks"])),
            self.model_name,
        )

    def _compute_loss_and_pred(self, logits, target, criterion, loss_type, seg_threshold):
        import torch
        import torch.nn.functional as F

        if loss_type == "CrossEntropy":
            loss = criterion(logits, target.squeeze(1))
            pred = torch.argmax(F.softmax(logits, dim=1), dim=1)
        else:
            probs = torch.sigmoid(logits)
            if loss_type == "BCELoss":
                loss = criterion(probs.squeeze(1), target.float().squeeze(1))
            else:
                loss = criterion(probs, target.float())
            pred = (probs >= seg_threshold).long().squeeze(1)
        return loss, pred

    def _train_single_fold(self, fold_idx, device, multi_gpu):
        import torch
        from torch import optim
        from torch.utils.data import DataLoader

        cfg = self.config
        train_fold_dir = os.path.join(self.data_dir, "Train", f"fold_{fold_idx}")
        val_fold_dir = os.path.join(self.data_dir, "Val", f"fold_{fold_idx}")
        test_fold_dir = os.path.join(self.data_dir, "Test", f"fold_{fold_idx}")
        gen_fold_mask = os.path.join(self.generated_masks_root, f"fold_{fold_idx}")
        os.makedirs(self.save_path, exist_ok=True)
        os.makedirs(gen_fold_mask, exist_ok=True)

        train_names = list_image_names(os.path.join(train_fold_dir, "images"))
        val_names = list_image_names(os.path.join(val_fold_dir, "images"))
        test_names = list_image_names(os.path.join(test_fold_dir, "images"))

        common_ds_kwargs = dict(
            h=cfg["Resize_h"],
            w=cfg["Resize_w"],
            mean=cfg["input_mean"],
            std=cfg["input_std"],
            in_channels=cfg["in_channels"],
            ONN=cfg["ONN"],
        )
        train_ds = SegData(train_fold_dir, img_names=train_names, out_channels=cfg["out_channels"], return_path=False, **common_ds_kwargs)
        val_ds = SegData(val_fold_dir, img_names=val_names, out_channels=cfg["out_channels"], return_path=False, **common_ds_kwargs)
        if cfg["Test_Mask"]:
            test_ds = SegData(test_fold_dir, img_names=test_names, out_channels=cfg["out_channels"], return_path=True, **common_ds_kwargs)
        else:
            test_ds = TestData(test_fold_dir, img_names=test_names, return_path=True, **common_ds_kwargs)

        pin = device.type == "cuda"
        bs = int(cfg["batch_size"])
        workers = int(cfg.get("num_workers", 2))
        train_dl = DataLoader(train_ds, batch_size=bs, shuffle=True, pin_memory=pin, num_workers=workers, drop_last=len(train_ds) > bs)
        val_dl = DataLoader(val_ds, batch_size=bs, shuffle=False, pin_memory=pin, num_workers=workers)
        test_dl = DataLoader(test_ds, batch_size=bs, shuffle=False, pin_memory=pin, num_workers=workers)

        if cfg.get("load_model"):
            ckpt = torch.load(cfg["load_model"], map_location=device)
            model = ckpt["model"].to(device) if isinstance(ckpt, dict) and "model" in ckpt else ckpt.to(device)
        else:
            model = Model_Factory_Class(
                model_to_load=cfg["model_to_load"],
                in_channels=cfg["in_channels"],
                out_channels=cfg["out_channels"],
                u_init_features=cfg["U_init_features"],
                q_order=cfg.get("q_order", 3),
                up_q_order=cfg.get("up_q_order", 1),
                out_q_order=cfg.get("out_q_order", 1),
                encoder_weights=cfg.get("encoder_weights", "imagenet"),
                decoder_attention=cfg.get("decoder_attention"),
            ).build(device=device, multi_gpu=multi_gpu)

        criterion = get_loss_function(cfg["lossType"], class_weights=cfg.get("class_weights"), device=device)
        if cfg["optim_fc"] == "Adam":
            optimizer = optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg.get("weight_decay", 1e-4))
        else:
            optimizer = optim.SGD(model.parameters(), lr=cfg["lr"], momentum=0.9, weight_decay=cfg.get("weight_decay", 1e-4))

        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=cfg["lr_factor"], patience=cfg["epochs_patience"]
        )

        best_val_loss = float("inf")
        epochs_no_improve = 0
        ckpt_path = os.path.join(self.save_path, f"{self.model_name}_fold_{fold_idx}_best.pt")
        history_rows = []
        seg_thresh = float(cfg.get("seg_threshold", 0.5))

        n_params_m = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
        print(f"\n{'=' * 72}")
        print(f"  Fold {fold_idx} | Model: {cfg['model_to_load']} ({n_params_m:.2f}M params) | Device: {device}")
        print(f"{'=' * 72}")

        for epoch in range(1, int(cfg["n_epochs"]) + 1):
            t0 = time.time()
            model.train()
            tr_loss, tr_dsc, tr_n = 0.0, 0.0, 0
            for data, target in train_dl:
                data, target = data.to(device, non_blocking=pin), target.to(device, non_blocking=pin)
                optimizer.zero_grad()
                logits = model(data)
                loss, pred = self._compute_loss_and_pred(logits, target, criterion, cfg["lossType"], seg_thresh)
                loss.backward()
                optimizer.step()
                _, _, dsc = compute_batch_metrics_torch(target.squeeze(1), pred)
                bsz = data.size(0)
                tr_loss += loss.item() * bsz
                tr_dsc += dsc * bsz
                tr_n += bsz

            model.eval()
            va_loss, va_dsc, va_n = 0.0, 0.0, 0
            with torch.no_grad():
                for data, target in val_dl:
                    data, target = data.to(device, non_blocking=pin), target.to(device, non_blocking=pin)
                    logits = model(data)
                    loss, pred = self._compute_loss_and_pred(logits, target, criterion, cfg["lossType"], seg_thresh)
                    _, _, dsc = compute_batch_metrics_torch(target.squeeze(1), pred)
                    bsz = data.size(0)
                    va_loss += loss.item() * bsz
                    va_dsc += dsc * bsz
                    va_n += bsz

            tr_loss /= max(tr_n, 1)
            tr_dsc /= max(tr_n, 1)
            va_loss /= max(va_n, 1)
            va_dsc /= max(va_n, 1)
            scheduler.step(va_loss)

            history_rows.append({
                "epoch": epoch, "train_loss": tr_loss, "val_loss": va_loss,
                "train_DSC": tr_dsc, "val_DSC": va_dsc,
            })
            print(
                f"  Epoch {epoch:03d}/{cfg['n_epochs']:03d} ({time.time() - t0:.1f}s) | "
                f"Train Loss: {tr_loss:.4f} DSC: {tr_dsc * 100:.2f}% | "
                f"Val Loss: {va_loss:.4f} DSC: {va_dsc * 100:.2f}%"
            )

            if va_loss < best_val_loss:
                best_val_loss = va_loss
                epochs_no_improve = 0
                torch.save({"state_dict": model.state_dict(), "config": cfg, "fold": fold_idx}, ckpt_path)
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= int(cfg["max_epochs_stop"]):
                    print(f"  [Early Stop] No validation improvement for {epochs_no_improve} epochs.")
                    break

        hist_df = pd.DataFrame(history_rows)
        hist_df.to_csv(os.path.join(self.save_path, f"history_fold_{fold_idx}.csv"), index=False)
        self._save_learning_curves(hist_df, fold_idx)

        # Load best weights for test evaluation & mask export
        best_ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(best_ckpt["state_dict"])
        model.eval()

        conv_fact = 255.0 if cfg["out_channels"] == 1 else 255.0 / (cfg["out_channels"] - 1)
        te_loss, te_acc, te_iou, te_dsc, te_n = 0.0, 0.0, 0.0, 0.0, 0

        with torch.no_grad():
            for batch in test_dl:
                if cfg["Test_Mask"]:
                    data, target, im_paths = batch
                    data, target = data.to(device, non_blocking=pin), target.to(device, non_blocking=pin)
                    logits = model(data)
                    loss, pred = self._compute_loss_and_pred(logits, target, criterion, cfg["lossType"], seg_thresh)
                    acc, iou, dsc = compute_batch_metrics_torch(target.squeeze(1), pred)
                    bsz = data.size(0)
                    te_loss += loss.item() * bsz
                    te_acc += acc * bsz
                    te_iou += iou * bsz
                    te_dsc += dsc * bsz
                    te_n += bsz
                else:
                    data, im_paths = batch
                    data = data.to(device, non_blocking=pin)
                    logits = model(data)
                    if cfg["lossType"] == "CrossEntropy":
                        pred = torch.argmax(torch.softmax(logits, dim=1), dim=1)
                    else:
                        pred = (torch.sigmoid(logits) >= seg_thresh).long().squeeze(1)

                for i, fname in enumerate(im_paths):
                    mask_arr = (pred[i].cpu().numpy() * conv_fact).astype(np.uint8)
                    Image.fromarray(mask_arr).save(os.path.join(gen_fold_mask, fname))

        fold_metrics = None
        if cfg["Test_Mask"] and te_n > 0:
            fold_metrics = {
                "Fold": f"fold_{fold_idx}",
                "Loss": round(te_loss / te_n, 4),
                "Accuracy_Pct": round((te_acc / te_n) * 100.0, 2),
                "IoU_Pct": round((te_iou / te_n) * 100.0, 2),
                "DSC_Pct": round((te_dsc / te_n) * 100.0, 2),
            }
            print(
                f"  [Test Fold {fold_idx}] Loss={fold_metrics['Loss']} | "
                f"Acc={fold_metrics['Accuracy_Pct']}% | IoU={fold_metrics['IoU_Pct']}% | DSC={fold_metrics['DSC_Pct']}%"
            )

        return fold_metrics

    def _save_learning_curves(self, hist_df, fold_idx):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        axes[0].plot(hist_df["epoch"], hist_df["train_loss"], label="Train Loss")
        axes[0].plot(hist_df["epoch"], hist_df["val_loss"], label="Val Loss")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Loss")
        axes[0].set_title(f"Loss Curve (Fold {fold_idx})")
        axes[0].legend()

        axes[1].plot(hist_df["epoch"], hist_df["train_DSC"] * 100.0, label="Train DSC")
        axes[1].plot(hist_df["epoch"], hist_df["val_DSC"] * 100.0, label="Val DSC")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("DSC (%)")
        axes[1].set_title(f"Dice Score Curve (Fold {fold_idx})")
        axes[1].legend()

        plt.tight_layout()
        plt.savefig(os.path.join(self.save_path, f"Curves_fold_{fold_idx}.png"), dpi=150)
        plt.close(fig)

    def run(self):
        import torch

        torch.manual_seed(int(self.config.get("seed", 42)))
        np.random.seed(int(self.config.get("seed", 42)))

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        multi_gpu = torch.cuda.is_available() and torch.cuda.device_count() > 1

        fold_range = self.config.get("fold_to_run") or []
        if fold_range:
            start_f, end_f = int(fold_range[0]), int(fold_range[1])
        else:
            start_f, end_f = 1, int(self.config["num_folds"])

        results = []
        for fold_idx in range(start_f, end_f + 1):
            m = self._train_single_fold(fold_idx, device, multi_gpu)
            if m is not None:
                results.append(m)

        if results:
            df = pd.DataFrame(results)
            avg_row = {
                "Fold": "Average",
                "Loss": round(df["Loss"].mean(), 4),
                "Accuracy_Pct": round(df["Accuracy_Pct"].mean(), 2),
                "IoU_Pct": round(df["IoU_Pct"].mean(), 2),
                "DSC_Pct": round(df["DSC_Pct"].mean(), 2),
            }
            df = pd.concat([df, pd.DataFrame([avg_row])], ignore_index=True)
            csv_path = os.path.join(self.save_path, f"{self.model_name}_summary.csv")
            df.to_csv(csv_path, index=False)
            try:
                xlsx_path = os.path.join(self.save_path, f"{self.model_name}_summary.xlsx")
                with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
                    df.to_excel(writer, sheet_name="Results", index=False)
            except ImportError:
                pass
            print("\n" + df.to_string(index=False))
            return df
        return None
