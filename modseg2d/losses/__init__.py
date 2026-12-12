def get_loss_function(loss_type, class_weights=None, device=None):
    """Instantiate a supported segmentation loss function."""
    import torch
    import torch.nn as nn
    from modseg2d.losses.segmentation_losses import CompoundLoss, DiceLoss
    from modseg2d.losses.weighted_focal_loss import WeightedFocalLoss

    if loss_type == "CrossEntropy":
        weight_tensor = None
        if class_weights is not None:
            weight_tensor = torch.tensor(class_weights, dtype=torch.float32)
            if device is not None:
                weight_tensor = weight_tensor.to(device)
        return nn.CrossEntropyLoss(weight=weight_tensor)
    if loss_type == "BCELoss":
        return nn.BCELoss()
    if loss_type == "DiceLoss":
        return DiceLoss()
    if loss_type == "CompoundLoss":
        return CompoundLoss()
    if loss_type == "FocalLoss":
        return WeightedFocalLoss()
    raise ValueError(
        f"Unsupported lossType '{loss_type}'. Choose from: DiceLoss, BCELoss, CrossEntropy, CompoundLoss, FocalLoss."
    )


__all__ = ["get_loss_function"]
