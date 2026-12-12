import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

# The 24 benchmarked encoder-decoder models from Hossain et al., Sensors (2023)
PAPER_ENCODERS = [
    ("Resnet18", "resnet18"),
    ("Resnet50", "resnet50"),
    ("Resnet152", "resnet152"),
    ("inceptionv4", "inceptionv4"),
    ("Inceptionresnetv2", "inceptionresnetv2"),
    ("Densenet121", "densenet121"),
    ("Densenet161", "densenet161"),
    ("Densenet201", "densenet201"),
]

PAPER_DECODERS = [
    ("UNet", "Unet"),
    ("UnetPlusPlus", "UnetPlusPlus"),
    ("FPN", "FPN"),
]

PAPER_24_MODELS = {
    f"{enc_label}_{dec_label}": (enc_key, dec_cls)
    for dec_label, dec_cls in PAPER_DECODERS
    for enc_label, enc_key in PAPER_ENCODERS
}

SELFONN_MODELS = [
    "Self_UNet",
    "SelfUNet_compact",
    "SelfUNet_super_compact",
    "SuperUNet_super_compact",
    "Super_FPN",
    "Attention_Super_FPN",
]

CUSTOM_CNN_MODELS = [
    "UNet",
    "UNet_org",
    "M_UNet",
    "K_UNet",
    "UNet_2Plus",
    "UNet_3Plus",
    "MultiResUNet",
    "DenseNet103_Tiramisu",
    "dla34up",
    "dla60up",
    "dla102up",
    "dla169up",
]


def list_available_models():
    """Return categorized dictionary of all supported segmentation models."""
    return {
        "paper_24_smp_models": list(PAPER_24_MODELS.keys()),
        "self_onn_models": list(SELFONN_MODELS),
        "custom_cnn_models": list(CUSTOM_CNN_MODELS),
        "dynamic_smp_syntax": "<encoder_name>*<DecoderClass> (e.g. densenet201*UnetPlusPlus, resnet50*FPN)",
    }


class Model_Factory_Class:
    """Unified factory instantiating all 24 Sensors-2023 models, Self-ONN models, custom UNets, and SMP models."""

    def __init__(
        self,
        model_to_load,
        in_channels=1,
        out_channels=1,
        u_init_features=32,
        q_order=3,
        up_q_order=1,
        out_q_order=1,
        encoder_weights="imagenet",
        decoder_attention=None,
    ):
        self.model_to_load = model_to_load
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.u_init_features = int(u_init_features)
        self.q_order = int(q_order)
        self.up_q_order = int(up_q_order)
        self.out_q_order = int(out_q_order)
        self.encoder_weights = encoder_weights
        self.decoder_attention = decoder_attention

    def build(self, device=None, multi_gpu=False):
        import torch
        import torch.nn as nn

        name = self.model_to_load

        # 1. Paper 24 benchmark models (SMP encoder x decoder)
        if name in PAPER_24_MODELS:
            import segmentation_models_pytorch as smp
            enc_key, dec_cls_name = PAPER_24_MODELS[name]
            dec_cls = getattr(smp, dec_cls_name)
            kwargs = {
                "encoder_name": enc_key,
                "encoder_weights": self.encoder_weights,
                "in_channels": self.in_channels,
                "classes": self.out_channels,
                "activation": None,
            }
            if dec_cls_name in ("Unet", "UnetPlusPlus") and self.decoder_attention:
                kwargs["decoder_attention_type"] = self.decoder_attention
            model = dec_cls(**kwargs)

        # 2. Dynamic SMP '<encoder>*<Decoder>' syntax (e.g. 'densenet201*UnetPlusPlus')
        elif "*" in name:
            import segmentation_models_pytorch as smp
            enc_key, dec_cls_name = [part.strip() for part in name.split("*", 1)]
            dec_cls = getattr(smp, dec_cls_name)
            kwargs = {
                "encoder_name": enc_key,
                "encoder_weights": self.encoder_weights,
                "in_channels": self.in_channels,
                "classes": self.out_channels,
                "activation": None,
            }
            if dec_cls_name in ("Unet", "UnetPlusPlus") and self.decoder_attention:
                kwargs["decoder_attention_type"] = self.decoder_attention
            model = dec_cls(**kwargs)

        # 3. Self-ONN & Super-ONN segmentation architectures
        elif name in SELFONN_MODELS:
            from medseg2d.models import selfonn_unet
            cls = getattr(selfonn_unet, name)
            model = cls(
                in_channels=self.in_channels,
                out_channels=self.out_channels,
                init_features=self.u_init_features,
                q_order=self.q_order,
                up_q_order=self.up_q_order,
                out_q_order=self.out_q_order,
            )

        # 4. Custom PyTorch 2D CNN architectures
        elif name == "UNet":
            from medseg2d.models.unet import UNet
            model = UNet(in_channels=self.in_channels, out_channels=self.out_channels, init_features=self.u_init_features)
        elif name == "UNet_org":
            from medseg2d.models.unet_org import UNet as UNetOrg
            model = UNetOrg(in_channels=self.in_channels, n_classes=self.out_channels)
        elif name == "M_UNet":
            from medseg2d.models.modified_unet import M_UNet
            model = M_UNet(in_channels=self.in_channels, out_channels=self.out_channels, init_features=self.u_init_features)
        elif name == "K_UNet":
            from medseg2d.models.keras_unet import K_UNet
            model = K_UNet(in_channels=self.in_channels, out_channels=self.out_channels, init_features=self.u_init_features)
        elif name == "UNet_2Plus":
            from medseg2d.models.unet_2plus import UNet_2Plus
            model = UNet_2Plus(in_channels=self.in_channels, n_classes=self.out_channels)
        elif name == "UNet_3Plus":
            from medseg2d.models.unet_3plus import UNet_3Plus
            model = UNet_3Plus(in_channels=self.in_channels, n_classes=self.out_channels)
        elif name == "MultiResUNet":
            from medseg2d.models.multires_unet import MultiResUNet
            model = MultiResUNet(in_features=self.u_init_features, alpha=1.67, in_channels=self.in_channels, out_channels=self.out_channels)
        elif name == "DenseNet103_Tiramisu":
            from medseg2d.models.tiramisu import DenseNet103
            model = DenseNet103(in_channels=self.in_channels, n_classes=self.out_channels)
        elif name in ("dla34up", "dla60up", "dla102up", "dla169up"):
            from medseg2d.models import dla_up
            fn = getattr(dla_up, name)
            model = fn(input_channels=self.in_channels, classes=self.out_channels, pretrained_base=self.encoder_weights)
        else:
            raise ValueError(
                f"Unknown model '{name}'. Run `medseg2d list-models` to see all supported architectures."
            )

        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = model.to(device)
        if multi_gpu and torch.cuda.device_count() > 1:
            model = nn.DataParallel(model)
        return model


def get_pretrained_model(
    model_to_load,
    u_init_features=32,
    in_channels=1,
    out_channels=1,
    train_on_gpu=None,
    multi_gpu=False,
    q_order=3,
    up_q_order=1,
    out_q_order=1,
    encoder_weights="imagenet",
    decoder_attention=None,
):
    """Backward-compatible helper mirroring the original `models.get_pretrained_model`."""
    import torch

    if train_on_gpu is None:
        train_on_gpu = torch.cuda.is_available()
    device = torch.device("cuda" if train_on_gpu and torch.cuda.is_available() else "cpu")
    factory = Model_Factory_Class(
        model_to_load=model_to_load,
        in_channels=in_channels,
        out_channels=out_channels,
        u_init_features=u_init_features,
        q_order=q_order,
        up_q_order=up_q_order,
        out_q_order=out_q_order,
        encoder_weights=encoder_weights,
        decoder_attention=decoder_attention,
    )
    return factory.build(device=device, multi_gpu=multi_gpu)
