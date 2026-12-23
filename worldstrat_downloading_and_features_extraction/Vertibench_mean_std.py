"""Mean and standard deviation per channel of the VertiBench Satellite dataset (see channel_statistics.py)."""

import multiprocessing as mp
import os

import numpy as np
import torch
from channel_statistics import data_root_parser, parse_data_root, print_channel_statistics
from torch.utils.data import ConcatDataset, Dataset

PARTIES = 16


class VertibenchData(Dataset):
    """Item: the [16, 13, 32, 32] images of the parties for one sample."""

    def __init__(self, data_path, split):
        self.data_path, self.split = data_path, split
        self.n = len(np.load(os.path.join(data_path, f"label_{split}.npy")))

    def __len__(self):
        return self.n

    def __getitem__(self, index):
        files = [f"satellite_party{i}_{self.split}_{index}.npy" for i in range(PARTIES)]
        return torch.stack([torch.from_numpy(np.load(os.path.join(self.data_path, f))).float() for f in files])


if __name__ == "__main__":
    mp.set_start_method("spawn")
    parser = data_root_parser(
        "Compute the per-channel mean and standard deviation of the Vertibench dataset.",
        "Folder containing the Vertibench files (label_train.npy, satellite_party*_*.npy), i.e. "
        "'.../satellite_dataset/Vertibench' (default: $DATA_ROOT, which must point to that folder).",
    )
    parser.add_argument("--batch-size", type=int, default=256, help="Number of samples per batch (default: 256).")
    args = parse_data_root(parser)
    print_channel_statistics(
        ConcatDataset([VertibenchData(args.data_root, split) for split in ("train", "test")]),
        batch_size=args.batch_size,
        images_of=lambda batch: batch.transpose(0, 1).flatten(0, 1),  # party after party, as stored
    )
