#!/bin/bash
# Chain G (VertiBench at 224 px) on a fresh A100 VM:  bash vbctl.sh launch chain 'bash run_chain_g.sh'
#   s12 encoder table at 224 px + FLOPs, s9 controls (parties, missing parties, exact DP, Pareto) for DINOv2-g and
#   CLIP-L at 224 px, s10 party-pooling heads, s4 inversion on DINOv2-g at 224 px, SplitNN with ImageNet-initialised
#   bottoms (RGB), FedOnce with its own Noise-As-Targets objective (13 bands), s13 encrypted-friendly linear heads.
cd "$(dirname "$0")"
source chain_lib.sh
cp -n ../paper_results/vb_controls.json /content/results/ 2>/dev/null
prepare_vb tenseal torchgeo
step s3pack s3_baselines.py pack
step s12 s12_vb224.py
export PE_SKIP=E1,E6
PE_MAIN=dinov2_g_224 PE_PAIRED=clip_l14_224,dinov2_g_224 PE_CONTROLS_OUT=vb224_controls_dinov2_g.json step s9g s9_controls.py
PE_MAIN=clip_l14_224 PE_SKIP=E1,E2,E5,E6 PE_CONTROLS_OUT=vb224_controls_clip_l14.json step s9c s9_controls.py
PE_POOL_NAMES=dinov2_g_224,clip_l14_224 PE_MAIN=dinov2_g_224 PE_POOL_OUT=vb224_pooling.json step s10 s10_pooling.py
PE_INV_FEAT=f7_dinov2_g_224 PE_INV_OUT=vb224_inversion step s4 s4_inversion.py
step s13 s13_he_heads.py
step s3pt s3_baselines.py splitnn --bands rgb --pretrained --seeds 0,1,2
step s3nat s3_baselines.py ssl --bands all --method nat
echo CHAIN_DONE
