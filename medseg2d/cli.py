import argparse
import json
import sys
from medseg2d import __version__
from medseg2d.config import default_config, load_config, save_config
from medseg2d.data.dataset import Fold_Splitter_Class
from medseg2d.engine.evaluator import Mask_Evaluator_Class
from medseg2d.models.registry import list_available_models


def build_parser():
    parser = argparse.ArgumentParser(
        prog="medseg2d",
        description="MedSeg2D-ONN: Modular 2D medical image segmentation framework (24 SMP CNNs, Self-ONN & Cascaded).",
    )
    parser.add_argument("-V", "--version", action="version", version=f"%(prog)s {__version__}")

    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("list-models", help="List all 24 Sensors-2023 benchmark models, Self-ONN, and custom CNNs.")

    p_init = subparsers.add_parser("init-config", help="Write a starter JSON experiment configuration file.")
    p_init.add_argument("-o", "--output", default="medseg2d_config.json", help="Destination JSON file path.")

    p_folds = subparsers.add_parser("prepare-folds", help="Split RawData/{images,masks} into k-fold Train/Val/Test folders.")
    p_folds.add_argument("--raw-dir", required=True, help="RawData directory containing images/ and masks/.")
    p_folds.add_argument("--output-dir", required=True, help="Destination Data/ directory for fold splits.")
    p_folds.add_argument("--folds", type=int, default=5, help="Number of CV folds (default: 5).")
    p_folds.add_argument("--val-ratio", type=float, default=0.1, help="Validation fraction of train+val pool (default: 0.1).")
    p_folds.add_argument("--seed", type=int, default=42, help="Random shuffle seed (default: 42).")

    p_train = subparsers.add_parser("train", help="Run k-fold segmentation training from a JSON config file.")
    p_train.add_argument("--config", required=True, help="Path to experiment JSON config file.")

    p_pred = subparsers.add_parser("predict", help="Run inference on a directory of images using a trained checkpoint.")
    p_pred.add_argument("--checkpoint", required=True, help="Trained .pt checkpoint path.")
    p_pred.add_argument("--input-dir", required=True, help="Directory of input MRI/CT images.")
    p_pred.add_argument("--output-dir", required=True, help="Destination directory for predicted binary masks.")
    p_pred.add_argument("--threshold", type=float, default=None, help="Optional probability cutoff override.")

    p_casc = subparsers.add_parser("predict-cascaded", help="Run 2-stage cascaded segmentation (generalized -> specialized routing).")
    p_casc.add_argument("--generalized-ckpt", required=True, help="Stage-1 generalized model checkpoint (.pt).")
    p_casc.add_argument("--specialized-ckpt", required=True, help="Stage-2 specialized small-liver model checkpoint (.pt).")
    p_casc.add_argument("--input-dir", required=True, help="Directory of input images.")
    p_casc.add_argument("--output-dir", required=True, help="Destination directory for cascaded masks.")
    p_casc.add_argument("--pixel-threshold", type=int, default=750, help="White pixel count threshold k routing slices to specialized network (default: 750).")

    p_eval = subparsers.add_parser("eval", help="Evaluate predicted masks against ground truth (DSC, IoU, Accuracy).")
    p_eval.add_argument("--gt-dir", required=True, help="Ground-truth mask directory.")
    p_eval.add_argument("--pred-dir", required=True, help="Predicted mask directory.")
    p_eval.add_argument("--save-csv", default=None, help="Optional path to export per-slice metrics CSV.")

    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)

    if args.command == "list-models":
        print(json.dumps(list_available_models(), indent=2))
    elif args.command == "init-config":
        out = save_config(default_config(), args.output)
        print(f"[MedSeg2D-ONN] Wrote starter config -> {out}")
    elif args.command == "prepare-folds":
        Fold_Splitter_Class(
            raw_data_dir=args.raw_dir,
            output_data_dir=args.output_dir,
            num_folds=args.folds,
            val_ratio=args.val_ratio,
            seed=args.seed,
        ).create_folds()
    elif args.command == "train":
        from medseg2d.engine.trainer import Segmentation_Trainer_Class
        cfg = load_config(args.config)
        Segmentation_Trainer_Class(cfg).run()
    elif args.command == "predict":
        from medseg2d.engine.predictor import Segmentation_Predictor_Class
        Segmentation_Predictor_Class(args.checkpoint).predict_directory(
            args.input_dir, args.output_dir, threshold=args.threshold
        )
    elif args.command == "predict-cascaded":
        from medseg2d.engine.predictor import Cascaded_Segmentation_Pipeline_Class
        Cascaded_Segmentation_Pipeline_Class(
            args.generalized_ckpt, args.specialized_ckpt, pixel_threshold=args.pixel_threshold
        ).predict_directory(args.input_dir, args.output_dir)
    elif args.command == "eval":
        Mask_Evaluator_Class(args.gt_dir, args.pred_dir).evaluate(save_csv=args.save_csv)

    sys.exit(0)


if __name__ == "__main__":
    main()
