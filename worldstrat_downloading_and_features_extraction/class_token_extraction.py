"""Extraction of the DINOv2 class tokens of a folder of images, shared by the *extract_features*.py scripts.

The images are normalised with the mean and standard deviation of their dataset and resized (DINOv2 requires image sides
that are multiples of 14).  One file "<image>_class_token.npy" is written per image, in the same sub-folders as the input.
"""

import argparse
import logging
import os
from logging.handlers import RotatingFileHandler

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModel

logger = logging.getLogger(__name__)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def setup_logging(log_file="feature_extraction.log"):
    logger.setLevel(logging.DEBUG)
    file_handler = RotatingFileHandler(log_file, maxBytes=10000000, backupCount=5)
    file_handler.setFormatter(logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s"))
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)


def parse_args(description, data_root_help, output_dir, batch_size):
    """output_dir, batch_size: defaults of the script."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--data-root", default=os.environ.get("DATA_ROOT"), help=data_root_help)
    parser.add_argument(
        "--output-dir",
        default=output_dir,
        help="Output folder for the extracted features, relative to --data-root unless absolute (default: %(default)s).",
    )
    parser.add_argument("--batch-size", type=int, default=batch_size, help="Number of images per batch (default: %(default)s).")
    args = parser.parse_args()
    if not args.data_root:
        parser.error("--data-root is required (or set the DATA_ROOT environment variable).")
    args.data_root = os.path.normpath(os.path.expanduser(args.data_root))
    return args


def class_token_path(image_path, input_dir, output_dir):
    """Only the .tiff extension is replaced: the VertiBench images (.npy) keep their name."""
    name = os.path.basename(image_path).replace(".tiff", "_class_token.npy")
    return os.path.join(output_dir, os.path.relpath(os.path.dirname(image_path), input_dir), name)


def extract_class_tokens(args, input_dir, is_image, load, transform, channels_list, replace=True, skip_errors=False, squeeze=False):
    """is_image: file name -> whether to process it.  load: path -> [C, H, W] array.  transform: (tensor, channels) -> tensor.

    channels_list: one group of three channels per class token, e.g. [[3, 2, 1], [4, 4, 4]] for RGB and channel 4 as a
    grayscale image; each saved file holds a [groups, d] array.  replace: also process images whose output exists.
    skip_errors: log a batch that fails and go on, instead of stopping.  squeeze: save [d] instead of [1, d] (one group)."""
    setup_logging()
    logger.info(f"Using device: {device}")
    input_dir = os.path.normpath(os.path.join(args.data_root, input_dir))
    output_dir = os.path.normpath(os.path.join(args.data_root, args.output_dir))
    os.makedirs(output_dir, exist_ok=True)

    logger.info("Loading model: facebook/dinov2-giant")
    model = AutoModel.from_pretrained("facebook/dinov2-giant").to(device)
    model.eval()

    logger.info("Scanning for files to process...")
    paths = [os.path.join(root, file) for root, _, files in os.walk(input_dir) for file in files if is_image(file)]
    if not replace:
        paths = [p for p in paths if not os.path.exists(class_token_path(p, input_dir, output_dir))]
    logger.info(f"Found {len(paths)} files to process")

    n_done = 0
    for i in tqdm(range(0, len(paths), args.batch_size), desc="Processing images"):
        batch = paths[i : i + args.batch_size]
        try:
            images = [load(path) for path in batch]
            inputs = [transform(torch.tensor(image[channels]).float(), channels) for image in images for channels in channels_list]
            with torch.no_grad():
                tokens = model(torch.stack(inputs).to(device)).pooler_output.cpu().numpy()
            for path, token in zip(batch, tokens.reshape(len(batch), len(channels_list), -1)):
                out = class_token_path(path, input_dir, output_dir)
                os.makedirs(os.path.dirname(out), exist_ok=True)
                np.save(out, token[0] if squeeze else token)
            n_done += len(batch)
        except Exception:
            logger.exception(f"Error processing batch {i // args.batch_size + 1}")
            if not skip_errors:
                raise
    logger.info(f"Class token extraction completed. Total images processed: {n_done}")
