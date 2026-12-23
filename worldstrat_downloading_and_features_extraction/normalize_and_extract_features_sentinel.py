"""Extract the DINOv2 class tokens of the RGB channels of the Sentinel L2A images (see class_token_extraction.py).

The mean and standard deviation of the channels were computed with Satellite_mean_std.py.
"""

import tifffile as tiff
from class_token_extraction import extract_class_tokens, parse_args
from torchvision.transforms import functional as TF

MEAN = [0.12543254, 0.13614272, 0.16135749, 0.17593418, 0.21157593, 0.26788434, 0.2906735, 0.2978914, 0.30594572, 0.33509994, 0.26702592, 0.20812556]
STD = [0.19563292, 0.19202784, 0.18203962, 0.18508251, 0.18341799, 0.16249457, 0.15715967, 0.15798034, 0.15200324, 0.22788922, 0.1411692, 0.13475654]


def transform(image, channels):
    return TF.normalize(TF.resize(image, (168, 168)), [MEAN[c] for c in channels], [STD[c] for c in channels])


if __name__ == "__main__":
    args = parse_args(
        "Extract DINOv2 class tokens from the Sentinel L2A images.",
        "Path to the 'satellite_dataset' folder (which contains 'lr_dataset') (default: $DATA_ROOT).",
        output_dir="extracted_features_giant_rgb_light_preprocess",
        batch_size=16,
    )
    extract_class_tokens(
        args,
        input_dir="lr_dataset",
        is_image=lambda file: file.endswith("L2A_data.tiff"),
        load=lambda path: tiff.imread(path).transpose(2, 0, 1),
        transform=transform,
        channels_list=[[3, 2, 1]],
    )
