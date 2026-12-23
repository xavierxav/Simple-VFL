"""Mean and standard deviation per channel of the SPOT pansharpened images (see channel_statistics.py)."""

import os

from channel_statistics import TiffDataset, data_root_parser, parse_data_root, print_channel_statistics, worldstrat_metadata
from dotenv import load_dotenv

if __name__ == "__main__":
    load_dotenv(dotenv_path=os.path.join("..", ".env"))
    args = parse_data_root(
        data_root_parser(
            "Compute the per-channel mean and standard deviation of the SPOT pansharpened dataset.",
            "Root folder containing the 'satellite_dataset' directory (default: $DATA_ROOT).",
        )
    )
    hr_dataset = os.path.join(args.data_root, "satellite_dataset", "hr_dataset")
    pois = worldstrat_metadata(args.data_root)["POI"].unique()
    print_channel_statistics(TiffDataset([os.path.join(hr_dataset, poi, f"{poi}_ps.tiff") for poi in pois]))

"""
Mean per channel:
[1128.9812, 1011.69165, 845.47516, 1919.2701]

Std per channel:
[1441.1455, 1388.0193, 1411.4835, 1362.1277]
"""
