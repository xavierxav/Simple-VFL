"""Mean and standard deviation per channel of the Sentinel L2A dataset (see channel_statistics.py)."""

import os

from channel_statistics import TiffDataset, data_root_parser, parse_data_root, print_channel_statistics, worldstrat_metadata

if __name__ == "__main__":
    args = parse_data_root(
        data_root_parser(
            "Compute the per-channel mean and standard deviation of the Sentinel L2A dataset.",
            "Root folder containing the 'satellite_dataset' directory (default: $DATA_ROOT).",
        )
    )
    df = worldstrat_metadata(args.data_root)
    lr_dataset = os.path.join(args.data_root, "satellite_dataset", "lr_dataset")
    print_channel_statistics(
        TiffDataset([os.path.join(lr_dataset, poi, "L2A", f"{poi}-{n}-L2A_data.tiff") for poi, n in zip(df["POI"], df["n"])])
    )

"""
Mean per channel:
[0.12543254, 0.13614272, 0.16135749, 0.17593418, 0.21157593, 0.26788434, 0.2906735, 0.2978914, 0.30594572, 0.33509994, 0.26702592, 0.20812556]

Std per channel:
[0.19563292, 0.19202784, 0.18203962, 0.18508251, 0.18341799, 0.16249457, 0.15715967, 0.15798034, 0.15200324, 0.22788922, 0.1411692, 0.13475654]
"""
