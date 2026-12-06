"""Shared pieces: label conversion, MONAI transforms, model factory."""
import numpy as np
import torch
from monai.config import KeysCollection
from monai.networks.nets import DynUNet, UNet
from monai.transforms import (
    CastToTyped,
    Compose,
    CropForegroundd,
    LoadImaged,
    MapTransform,
    NormalizeIntensityd,
    RandFlipd,
    RandScaleIntensityd,
    RandShiftIntensityd,
    RandSpatialCropd,
    SpatialPadd,
)

REGIONS = ["TC", "WT", "ET"]  # output channel order


class ConvertBratsLabelsd(MapTransform):
    """BraTS labels {0,1(NCR),2(ED),4(ET)} -> 3 overlapping binary channels:
    TC = NCR+ET (1,4), WT = NCR+ED+ET (1,2,4), ET = 4.
    (Label 3 is also treated as ET, for compatibility with BraTS 2023 style data.)"""

    def __init__(self, keys: KeysCollection, allow_missing_keys: bool = False):
        super().__init__(keys, allow_missing_keys)

    def __call__(self, data):
        d = dict(data)
        for key in self.key_iterator(d):
            lab = d[key]
            lab = lab[0] if lab.ndim == 4 else lab  # drop channel dim if present
            et = (lab == 4) | (lab == 3)
            tc = et | (lab == 1)
            wt = tc | (lab == 2)
            out = torch.stack([tc, wt, et], 0) if isinstance(lab, torch.Tensor) else np.stack([tc, wt, et], 0)
            d[key] = out
        return d


def regions_to_brats_labels(pred: np.ndarray) -> np.ndarray:
    """(3,H,W,D) binary TC/WT/ET -> single label map with BraTS values {0,1,2,4}."""
    tc, wt, et = pred[0] > 0, pred[1] > 0, pred[2] > 0
    out = np.zeros(pred.shape[1:], dtype=np.uint8)
    out[wt] = 2
    out[tc] = 1
    out[et] = 4
    return out


def get_transforms(roi, train: bool, crop_eval: bool = False):
    """crop_eval=True crops evaluation volumes to the brain as well (used for validation during
    training, so that train and validation see the same input distribution)."""
    keys = ["image", "label"]
    deterministic = [
        LoadImaged(keys=keys, image_only=True, ensure_channel_first=True),
        ConvertBratsLabelsd(keys="label"),
        NormalizeIntensityd(keys="image", nonzero=True, channel_wise=True),
    ]
    if train or crop_eval:
        # crop to the brain (evaluate.py --crop_brain does the equivalent at test time)
        deterministic.append(CropForegroundd(keys=keys, source_key="image"))
    # store the cache compactly: float16 image, uint8 label
    deterministic.append(CastToTyped(keys=keys, dtype=(np.float16, np.uint8)))
    if not train:
        return Compose(deterministic + [CastToTyped(keys=keys, dtype=(np.float32, np.float32))])
    rand = [
        SpatialPadd(keys=keys, spatial_size=roi),
        RandSpatialCropd(keys=keys, roi_size=roi, random_size=False),
        RandFlipd(keys=keys, prob=0.5, spatial_axis=0),
        RandFlipd(keys=keys, prob=0.5, spatial_axis=1),
        RandFlipd(keys=keys, prob=0.5, spatial_axis=2),
        CastToTyped(keys=keys, dtype=(np.float32, np.float32)),
        RandScaleIntensityd(keys="image", factors=0.1, prob=1.0),
        RandShiftIntensityd(keys="image", offsets=0.1, prob=1.0),
    ]
    return Compose(deterministic + rand)


def build_model(arch: str = "dynunet") -> torch.nn.Module:
    if arch == "dynunet":
        # nnU-Net style 3D U-Net (6 levels, instance norm, LeakyReLU)
        strides = [1, 2, 2, 2, 2, 2]
        return DynUNet(
            spatial_dims=3,
            in_channels=4,
            out_channels=3,
            kernel_size=[3] * len(strides),
            strides=strides,
            upsample_kernel_size=strides[1:],
            filters=[32, 64, 128, 256, 320, 320],
            norm_name="instance",
            res_block=False,
            deep_supervision=False,
        )
    if arch == "unet":
        # classic MONAI 3D U-Net with residual units
        return UNet(
            spatial_dims=3,
            in_channels=4,
            out_channels=3,
            channels=(32, 64, 128, 256, 320),
            strides=(2, 2, 2, 2),
            num_res_units=2,
            norm="INSTANCE",
        )
    raise ValueError(f"unknown arch {arch}")
