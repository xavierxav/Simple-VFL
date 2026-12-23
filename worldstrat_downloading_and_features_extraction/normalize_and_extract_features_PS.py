"""Extract the DINOv2 class tokens of the RGB channels of the SPOT pansharpened images (see class_token_extraction.py).

The images are resized to 1050x1050.  Even with an 80 GB GPU the batch size had to be lowered to 8 to avoid going out of
memory; it took around 2 hours to process all the images.  The mean and standard deviation of the channels were computed
with Satellite_PS_mean_std.py.  Images whose class token is already saved are skipped.
"""

import tifffile as tiff
from class_token_extraction import extract_class_tokens, parse_args
from torchvision.transforms import functional as TF

MEAN = [1128.9812, 1011.69165, 845.47516, 1919.2701]
STD = [1441.1455, 1388.0193, 1411.4835, 1362.1277]


def transform(image, channels):
    return TF.normalize(TF.resize(image, (1050, 1050)), [MEAN[c] for c in channels], [STD[c] for c in channels])


if __name__ == "__main__":
    args = parse_args(
        "Extract DINOv2 class tokens from the SPOT pansharpened images.",
        "Path to the 'satellite_dataset' folder (which contains 'hr_dataset') (default: $DATA_ROOT).",
        output_dir="extracted_features_giant_ps_normalized",
        batch_size=8,
    )
    extract_class_tokens(
        args,
        input_dir="hr_dataset",
        is_image=lambda file: file.endswith("ps.tiff"),
        load=lambda path: tiff.imread(path).transpose(2, 0, 1),
        transform=transform,
        channels_list=[[0, 1, 2]],
        replace=False,
        skip_errors=True,
    )
