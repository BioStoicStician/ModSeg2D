import os
import numpy as np
import pandas as pd
from PIL import Image
from medseg2d.data.dataset import list_image_names
from medseg2d.engine.metrics import compute_dsc_np, compute_iou_np, compute_pixel_acc_np


class Mask_Evaluator_Class:
    """Evaluates directories of predicted vs. ground-truth binary masks (DSC, IoU, Pixel Accuracy)."""

    def __init__(self, gt_dir, pred_dir, threshold=128):
        self.gt_dir = os.path.abspath(os.path.expanduser(gt_dir))
        self.pred_dir = os.path.abspath(os.path.expanduser(pred_dir))
        self.threshold = int(threshold)

    def _read_mask(self, path):
        arr = np.array(Image.open(path).convert("L"))
        return (arr >= self.threshold).astype(np.uint8)

    def evaluate(self, save_csv=None):
        gt_names = list_image_names(self.gt_dir)
        rows = []
        all_gt = []
        all_pred = []

        for fname in gt_names:
            pred_path = os.path.join(self.pred_dir, fname)
            if not os.path.isfile(pred_path):
                print(f"  [WARN] Missing prediction mask for '{fname}', skipping.")
                continue
            gt_m = self._read_mask(os.path.join(self.gt_dir, fname))
            pr_m = self._read_mask(pred_path)
            if pr_m.shape != gt_m.shape:
                pr_m = np.array(
                    Image.fromarray(pr_m * 255).resize((gt_m.shape[1], gt_m.shape[0]), Image.NEAREST)
                ) >= self.threshold
                pr_m = pr_m.astype(np.uint8)

            rows.append({
                "File": fname,
                "Accuracy_Pct": round(compute_pixel_acc_np(gt_m, pr_m) * 100.0, 4),
                "IoU_Pct": round(compute_iou_np(gt_m, pr_m) * 100.0, 4),
                "DSC_Pct": round(compute_dsc_np(gt_m, pr_m) * 100.0, 4),
            })
            all_gt.append(gt_m)
            all_pred.append(pr_m)

        df = pd.DataFrame(rows)
        global_acc = compute_pixel_acc_np(all_gt, all_pred) * 100.0 if all_gt else 0.0
        global_iou = compute_iou_np(all_gt, all_pred) * 100.0 if all_gt else 0.0
        global_dsc = compute_dsc_np(all_gt, all_pred) * 100.0 if all_gt else 0.0

        print("\n[MedSeg2D-ONN] Mask Evaluation Summary")
        print("-" * 48)
        print(f"  Evaluated Slices  : {len(df)}")
        print(f"  Global Accuracy   : {global_acc:.2f}%")
        print(f"  Global IoU        : {global_iou:.2f}%")
        print(f"  Global Dice (DSC) : {global_dsc:.2f}%")
        if not df.empty:
            print(f"  Mean Slice DSC    : {df['DSC_Pct'].mean():.2f}% (+/- {df['DSC_Pct'].std(ddof=0):.2f}%)")

        if save_csv:
            out_csv = os.path.abspath(os.path.expanduser(save_csv))
            os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
            df.to_csv(out_csv, index=False)
            print(f"  Per-slice CSV     : {out_csv}")

        return {
            "global_accuracy": global_acc,
            "global_iou": global_iou,
            "global_dsc": global_dsc,
            "per_slice_df": df,
        }
