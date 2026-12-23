"""Extract the DINOv2 class tokens of the RGB channels of the VertiBench Satellite images (see class_token_extraction.py).

This can be useful to compare with their baseline.  Their dataset comes from WorldStrat, but with L1C images instead of
L2A, and pixels transformed to integers between 0 and 255.  The mean and standard deviation of the channels were computed
with Vertibench_mean_std.py.
"""

import numpy as np
from class_token_extraction import extract_class_tokens, parse_args
from torchvision.transforms import functional as TF

MEAN = [81.22718, 71.60518, 68.65638, 71.84505, 80.67904, 107.35618, 121.81858, 117.40219, 131.74495, 39.24643, 1.0040737, 111.348335, 78.19384]
STD = [37.995075, 38.487247, 37.658237, 46.64616, 44.534966, 42.94063, 46.846764, 46.01008, 50.308132, 24.336931, 4.5140524, 60.380325, 51.48326]


def transform(image, channels):
    return TF.resize(TF.normalize(image, [MEAN[c] for c in channels], [STD[c] for c in channels]), (168, 168))


if __name__ == "__main__":
    args = parse_args(
        "Extract DINOv2 class tokens from the Vertibench satellite images.",
        "Path to the 'satellite_dataset' folder (which contains the 'Vertibench' folder) (default: $DATA_ROOT).",
        output_dir="extracted_features_giant_rgb_Vertibench",
        batch_size=4096,
    )
    extract_class_tokens(
        args,
        input_dir="Vertibench",
        is_image=lambda file: "satellite" in file,
        load=np.load,
        transform=transform,
        channels_list=[[3, 2, 1]],
        skip_errors=True,
        squeeze=True,
    )
