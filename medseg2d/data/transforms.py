import numpy as np


def transforms_aug(scale=None, angle=None, flip_prob=None):
    """Compose paired (image, mask) geometric augmentations."""
    ops = []
    if scale is not None:
        ops.append(Scale(scale))
    if angle is not None:
        ops.append(Rotate(angle))
    if flip_prob is not None:
        ops.append(HorizontalFlip(flip_prob))

    def _apply(sample):
        for op in ops:
            sample = op(sample)
        return sample

    return _apply


class Scale:
    def __init__(self, scale):
        self.scale = float(scale)

    def __call__(self, sample):
        from skimage.transform import rescale

        image, mask = sample
        img_size = image.shape[0]
        factor = np.random.uniform(low=1.0 - self.scale, high=1.0 + self.scale)
        ch_axis_img = -1 if image.ndim == 3 else None
        ch_axis_msk = -1 if mask.ndim == 3 else None

        image = rescale(
            image, factor, channel_axis=ch_axis_img,
            preserve_range=True, mode="constant", anti_aliasing=False,
        )
        mask = rescale(
            mask, factor, order=0, channel_axis=ch_axis_msk,
            preserve_range=True, mode="constant", anti_aliasing=False,
        )

        if factor < 1.0:
            diff = (img_size - image.shape[0]) / 2.0
            pad_hw = (int(np.floor(diff)), int(np.ceil(diff)))
            pad_img = (pad_hw, pad_hw) + (((0, 0),) if image.ndim == 3 else ())
            pad_msk = (pad_hw, pad_hw) + (((0, 0),) if mask.ndim == 3 else ())
            image = np.pad(image, pad_img, mode="constant", constant_values=0)
            mask = np.pad(mask, pad_msk, mode="constant", constant_values=0)
        else:
            x_min = (image.shape[0] - img_size) // 2
            x_max = x_min + img_size
            image = image[x_min:x_max, x_min:x_max, ...]
            mask = mask[x_min:x_max, x_min:x_max, ...]

        return image, mask


class Rotate:
    def __init__(self, angle):
        self.angle = float(angle)

    def __call__(self, sample):
        from skimage.transform import rotate

        image, mask = sample
        deg = np.random.uniform(low=-self.angle, high=self.angle)
        image = rotate(image, deg, resize=False, preserve_range=True, mode="constant")
        mask = rotate(mask, deg, resize=False, order=0, preserve_range=True, mode="constant")
        return image, mask


class HorizontalFlip:
    def __init__(self, flip_prob):
        self.flip_prob = float(flip_prob)

    def __call__(self, sample):
        image, mask = sample
        if np.random.rand() > self.flip_prob:
            return image, mask
        return np.fliplr(image).copy(), np.fliplr(mask).copy()
