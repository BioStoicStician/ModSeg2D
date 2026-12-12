import json
import os


def default_config():
    """Return default 5-fold 2D medical image segmentation configuration (CHAOS T1-DUAL Liver preset)."""
    return {
        "parentdir": "./workspace",
        "data_dir": "./workspace/Data",
        "results_path": "./workspace/Results",
        "generated_masks": "./workspace/Generated_Masks",
        "model_type": "SMP",                     # 'SMP' or 'Custom'
        "model_to_load": "Densenet201_UnetPlusPlus",
        "model_name": "Densenet201_UnetPlusPlus_T1Liver",
        "decoder_attention": None,               # None or 'scse'
        "encoder_weights": "imagenet",           # 'imagenet' or None
        "ONN": False,                            # True when using Self-ONN / Super-ONN models
        "q_order": 3,                            # Taylor polynomial order for Self-ONN layers
        "up_q_order": 1,
        "out_q_order": 1,
        "U_init_features": 32,
        "in_channels": 1,                        # 1 for grayscale MRI/CT, 3 for RGB / 3-CH
        "out_channels": 1,                       # 1 for binary (DiceLoss/BCELoss), >1 for multi-class
        "input_mean": [0.1702],
        "input_std": [0.1921],
        "Resize_h": 256,
        "Resize_w": 256,
        "batch_size": 16,
        "optim_fc": "Adam",                      # 'Adam' or 'SGD'
        "lr": 1e-4,
        "weight_decay": 1e-4,
        "lossType": "DiceLoss",                  # 'DiceLoss', 'BCELoss', 'CrossEntropy', 'CompoundLoss', 'FocalLoss'
        "class_weights": None,
        "n_epochs": 40,
        "epochs_patience": 5,
        "lr_factor": 0.2,
        "max_epochs_stop": 10,
        "num_folds": 5,
        "fold_to_run": [],                       # [] = all folds, or [start, end] inclusive e.g. [1, 5]
        "seg_threshold": 0.5,
        "Test_Mask": True,
        "load_model": None,
        "num_workers": 2,
        "seed": 42,
    }


def load_config(json_path):
    cfg = default_config()
    with open(os.path.abspath(os.path.expanduser(json_path)), "r", encoding="utf-8") as fh:
        user_cfg = json.load(fh)
    cfg.update(user_cfg)
    return cfg


def save_config(cfg, json_path):
    out_path = os.path.abspath(os.path.expanduser(json_path))
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(cfg, fh, indent=2)
        fh.write("\n")
    return out_path
