"""Mean and standard deviation of each channel of a dataset of images, shared by the *_mean_std.py scripts.

All images are loaded in CPU memory, then the statistics are computed on the GPU, channel after channel.
It takes a lot of GPU memory but it is still doable on a 80 Gb GPU.
"""

import argparse
import os

import pandas as pd
import tifffile as tiff
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

EXCLUDED_POIS = ["ASMSpotter-1-1-1", "Landcover-1062091", "UNHCR-HUNs002665"]


def data_root_parser(description, data_root_help):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--data-root", default=os.environ.get("DATA_ROOT"), help=data_root_help)
    return parser


def parse_data_root(parser):
    """Parsed arguments, with a normalised data_root (--data-root, or $DATA_ROOT)."""
    args = parser.parse_args()
    if not args.data_root:
        parser.error("--data-root is required (or set the DATA_ROOT environment variable).")
    args.data_root = os.path.normpath(os.path.expanduser(args.data_root))
    return args


def worldstrat_metadata(data_root):
    """metadata.csv of WorldStrat: one row per (POI, revisit n), without the excluded POIs."""
    df = pd.read_csv(os.path.join(data_root, "satellite_dataset", "metadata.csv"), sep=None, engine="python")
    df = df.rename(columns={df.columns[0]: "POI"})
    return df.loc[~df["POI"].isin(EXCLUDED_POIS)].reset_index(drop=True)


class TiffDataset(Dataset):
    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        return torch.tensor(tiff.imread(self.paths[idx]), dtype=torch.float32).permute(2, 0, 1)


def channel_mean_std(all_data, device):
    means, stds = [], []
    for channel in range(all_data.shape[1]):
        channel_data = all_data[:, channel].to(device)
        means.append(torch.mean(channel_data))
        stds.append(torch.std(channel_data))
        print(f"Channel {channel} - Mean: {means[-1].item():.6f}, Std: {stds[-1].item():.6f}")
        del channel_data
        torch.cuda.empty_cache()
    return torch.tensor(means), torch.tensor(stds)


def print_channel_statistics(dataset, batch_size=32, images_of=lambda batch: batch):
    """images_of: the [N, C, H, W] images of a batch of the data loader."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=4, pin_memory=True)
    all_data = torch.cat([images_of(batch) for batch in tqdm(loader, desc="Loading all data to CPU")], dim=0)
    print(f"Data loaded. Shape: {all_data.shape}")
    mean, std = channel_mean_std(all_data, device)
    print("\nMean per channel:")
    print(mean.numpy())
    print("\nStd per channel:")
    print(std.numpy())
