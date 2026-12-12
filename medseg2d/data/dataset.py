import os
import random
import re
import shutil
import numpy as np
from PIL import Image


IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def sorted_alphanumeric(items):
    convert = lambda text: int(text) if text.isdigit() else text.lower()
    alphanum_key = lambda key: [convert(c) for c in re.split("([0-9]+)", key)]
    return sorted(items, key=alphanum_key)


def list_image_names(directory_path):
    """Return naturally sorted image filenames inside a directory."""
    if not os.path.isdir(directory_path):
        raise FileNotFoundError(f"Directory not found: {directory_path}")
    return sorted_alphanumeric(
        f for f in os.listdir(directory_path)
        if not f.startswith(".")
        and f.lower().endswith(IMAGE_EXTENSIONS)
        and os.path.isfile(os.path.join(directory_path, f))
    )


class Fold_Splitter_Class:
    """Pure-Python k-fold Train/Val/Test splitter (replaces manual MATLAB CreateFolds.m workflow)."""

    def __init__(self, raw_data_dir, output_data_dir, num_folds=5, val_ratio=0.1, seed=42):
        self.raw_data_dir = os.path.abspath(os.path.expanduser(raw_data_dir))
        self.output_data_dir = os.path.abspath(os.path.expanduser(output_data_dir))
        self.num_folds = int(num_folds)
        self.val_ratio = float(val_ratio)
        self.seed = int(seed)

    def create_folds(self):
        img_src = os.path.join(self.raw_data_dir, "images")
        msk_src = os.path.join(self.raw_data_dir, "masks")
        img_names = list_image_names(img_src)
        if not img_names:
            raise ValueError(f"No images found inside {img_src}")

        rng = random.Random(self.seed)
        shuffled = list(img_names)
        rng.shuffle(shuffled)

        chunks = np.array_split(shuffled, self.num_folds)
        summary = {}

        for fold_idx in range(1, self.num_folds + 1):
            test_files = list(chunks[fold_idx - 1])
            train_val_pool = [f for i, ch in enumerate(chunks) if i != fold_idx - 1 for f in ch]
            n_val = max(1, int(round(len(train_val_pool) * self.val_ratio)))
            val_files = train_val_pool[:n_val]
            train_files = train_val_pool[n_val:]

            for split_name, files in (("Train", train_files), ("Val", val_files), ("Test", test_files)):
                img_dst = os.path.join(self.output_data_dir, split_name, f"fold_{fold_idx}", "images")
                msk_dst = os.path.join(self.output_data_dir, split_name, f"fold_{fold_idx}", "masks")
                os.makedirs(img_dst, exist_ok=True)
                os.makedirs(msk_dst, exist_ok=True)

                for fname in files:
                    shutil.copy2(os.path.join(img_src, fname), os.path.join(img_dst, fname))
                    mask_path = os.path.join(msk_src, fname)
                    if os.path.isfile(mask_path):
                        shutil.copy2(mask_path, os.path.join(msk_dst, fname))

            summary[f"fold_{fold_idx}"] = {
                "train": len(train_files),
                "val": len(val_files),
                "test": len(test_files),
            }
            print(
                f"  [Fold {fold_idx}/{self.num_folds}] "
                f"Train={len(train_files)} | Val={len(val_files)} | Test={len(test_files)}"
            )

        print(f"[MedSeg2D-ONN] Created {self.num_folds}-fold splits in {self.output_data_dir}")
        return summary


def _make_seg_dataset_classes():
    import torch
    from torch.utils.data import Dataset
    from torchvision import transforms

    class _SegData(Dataset):
        """Paired (image, mask) PyTorch dataset supporting standard CNN and Self-ONN [-1, 1] scaling."""

        def __init__(
            self,
            root_dir,
            images_path="images",
            masks_path="masks",
            img_names=None,
            h=256,
            w=256,
            mean=(0.1702,),
            std=(0.1921,),
            in_channels=1,
            out_channels=1,
            return_path=False,
            ONN=False,
            augment=None,
        ):
            self.root_dir = root_dir
            self.images_path = images_path
            self.masks_path = masks_path
            self.img_names = list(img_names) if img_names is not None else list_image_names(
                os.path.join(root_dir, images_path)
            )
            self.h = int(h)
            self.w = int(w)
            self.mean = list(mean)
            self.std = list(std)
            self.in_channels = int(in_channels)
            self.out_channels = int(out_channels)
            self.return_path = bool(return_path)
            self.ONN = bool(ONN)
            self.augment = augment

            self.conv_fact = 1.0 if self.out_channels == 1 else float(self.out_channels - 1)

            img_ops = [transforms.Resize((self.h, self.w)), transforms.ToTensor()]
            if not self.ONN:
                img_ops.append(transforms.Normalize(mean=self.mean, std=self.std))
            self.img_transforms = transforms.Compose(img_ops)

            self.mask_transforms = transforms.Compose([
                transforms.Resize((self.h, self.w), interpolation=transforms.InterpolationMode.NEAREST),
                transforms.ToTensor(),
            ])

        def __len__(self):
            return len(self.img_names)

        def __getitem__(self, index):
            fname = self.img_names[index]
            img_mode = "L" if self.in_channels == 1 else "RGB"
            image_pil = Image.open(os.path.join(self.root_dir, self.images_path, fname)).convert(img_mode)
            mask_pil = Image.open(os.path.join(self.root_dir, self.masks_path, fname)).convert("L")

            if self.augment is not None:
                img_np, msk_np = self.augment((np.array(image_pil), np.array(mask_pil)))
                image_pil = Image.fromarray(np.uint8(np.clip(img_np, 0, 255)))
                mask_pil = Image.fromarray(np.uint8(np.clip(msk_np, 0, 255)))

            image = self.img_transforms(image_pil)
            if self.ONN:
                image = 2.0 * image - 1.0

            mask = (self.mask_transforms(mask_pil) * self.conv_fact).round().long()
            if self.return_path:
                return image, mask, fname
            return image, mask

    class _TestData(Dataset):
        """Image-only PyTorch dataset for mask-free inference."""

        def __init__(
            self,
            root_dir,
            images_path="images",
            img_names=None,
            h=256,
            w=256,
            mean=(0.1702,),
            std=(0.1921,),
            in_channels=1,
            return_path=True,
            ONN=False,
        ):
            self.root_dir = root_dir
            self.images_path = images_path
            self.img_names = list(img_names) if img_names is not None else list_image_names(
                os.path.join(root_dir, images_path)
            )
            self.h = int(h)
            self.w = int(w)
            self.mean = list(mean)
            self.std = list(std)
            self.in_channels = int(in_channels)
            self.return_path = bool(return_path)
            self.ONN = bool(ONN)

            img_ops = [transforms.Resize((self.h, self.w)), transforms.ToTensor()]
            if not self.ONN:
                img_ops.append(transforms.Normalize(mean=self.mean, std=self.std))
            self.img_transforms = transforms.Compose(img_ops)

        def __len__(self):
            return len(self.img_names)

        def __getitem__(self, index):
            fname = self.img_names[index]
            img_mode = "L" if self.in_channels == 1 else "RGB"
            image_pil = Image.open(os.path.join(self.root_dir, self.images_path, fname)).convert(img_mode)
            image = self.img_transforms(image_pil)
            if self.ONN:
                image = 2.0 * image - 1.0
            if self.return_path:
                return image, fname
            return image

    return _SegData, _TestData


def SegData(*args, **kwargs):
    cls, _ = _make_seg_dataset_classes()
    return cls(*args, **kwargs)


def TestData(*args, **kwargs):
    _, cls = _make_seg_dataset_classes()
    return cls(*args, **kwargs)
