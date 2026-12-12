import numpy as np


def compute_dsc_np(y_true, y_pred, eps=1e-7):
    """Compute binary Dice Similarity Coefficient (DSC) on NumPy arrays."""
    yt = (np.asarray(y_true) > 0).astype(np.float64)
    yp = (np.asarray(y_pred) > 0).astype(np.float64)
    inter = float(np.sum(yt * yp))
    denom = float(np.sum(yt) + np.sum(yp))
    if denom == 0.0:
        return 1.0
    return (2.0 * inter + eps) / (denom + eps)


def compute_iou_np(y_true, y_pred, eps=1e-7):
    """Compute binary Intersection-over-Union (Jaccard Index) on NumPy arrays."""
    yt = (np.asarray(y_true) > 0).astype(np.float64)
    yp = (np.asarray(y_pred) > 0).astype(np.float64)
    inter = float(np.sum(yt * yp))
    union = float(np.sum((yt + yp) > 0))
    if union == 0.0:
        return 1.0
    return (inter + eps) / (union + eps)


def compute_pixel_acc_np(y_true, y_pred):
    """Compute pixel-wise binary accuracy on NumPy arrays."""
    yt = (np.asarray(y_true) > 0).astype(np.uint8)
    yp = (np.asarray(y_pred) > 0).astype(np.uint8)
    return float(np.mean(yt == yp))


def compute_batch_metrics_torch(target, pred):
    """Compute batch accuracy, IoU, and DSC for binary segmentation tensors."""
    t_bin = (target > 0).float().view(-1)
    p_bin = (pred > 0).float().view(-1)
    acc = float((t_bin == p_bin).float().mean().item())
    inter = float((t_bin * p_bin).sum().item())
    sum_tp = float(t_bin.sum().item() + p_bin.sum().item())
    union = float(((t_bin + p_bin) > 0).float().sum().item())
    dsc = 1.0 if sum_tp == 0.0 else (2.0 * inter) / sum_tp
    iou = 1.0 if union == 0.0 else inter / union
    return acc, iou, dsc
