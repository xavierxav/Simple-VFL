#!/bin/bash
# Colab chain for stage 29 (VertiBench site folds: logit heads, FedOnce, CLIP-B LoRA split).  Run from paper_experiments.
set -x
W=/content/vertibench
mkdir -p $W /content/cache/vb
pip install -q py7zr peft
export PE_RAW=$W/sat/Vertibench PE_CACHE=/content/cache/vb PE_OUT=/content/results PYTHONUNBUFFERED=1
if [ ! -f $PE_CACHE/full13_test.npy.ok ]; then
  [ -f $W/Vertibench.7z ] || curl -sSL --retry 8 --retry-delay 10 -o $W/Vertibench.7z https://huggingface.co/datasets/xavvierxav/L1C_dataset/resolve/main/Vertibench.7z
  python -c "import py7zr; py7zr.SevenZipFile('$W/Vertibench.7z', 'r').extractall(path='$W/sat')"
  python -u s26_vb_sitefolds.py data || exit 1
  rm -rf $W
fi
python -u s29_vb_site_extras.py logits
python -u s29_vb_site_extras.py fedonce --method nat
python -u s29_vb_site_extras.py lora --folds 0,1,2,3,4
python -u s29_vb_site_extras.py fedonce --method simclr
echo CHAIN_DONE
