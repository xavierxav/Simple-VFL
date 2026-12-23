#!/bin/bash
# Chain B2 (third review, VertiBench + MILK10k): audit of the frozen heads (kept probabilities, four-logit head, linkage
# with a re-encoded gallery, nearest public location, fingerprints), DP with per-party clipping (accuracy and inversion),
# MILK10k split learning with frozen bottoms under the LoRA recipe, CLIP-B split learning on VertiBench, and the
# VertiBench SplitNN reproduction with kept probabilities (paired tests).
#   VB_SESSION=simple-vfl-vb bash vbctl.sh launch chain 'bash run_chain_b2.sh'
cd "$(dirname "$0")"
source chain_lib.sh
pip uninstall -y -q torchao > /dev/null 2>&1  # recent peft refuses the torchao of the Colab image (not needed here)
prepare_vb torchgeo peft
step s3pack s3_baselines.py pack
step extract -c "import s12_vb224 as s; s.extract(['clip_l14_224', 'dinov2_g_224', 'clip_b16_224'])"
step audit_fp s22_vb_audit.py fingerprint
step audit_preds s22_vb_audit.py preds
step audit_link s22_vb_audit.py linkage
step audit_nn s22_vb_audit.py nnpublic
PE_SKIP=E1,E2,E3,E5,E6,E7 PE_MAIN=dinov2_g_224 PE_PAIRED=dinov2_g_224 PE_CONTROLS_OUT=vb224_controls_dinov2_g_dp.json step s9dp s9_controls.py
PE_INV_V2=1 PE_INV_EPOCHS=40 PE_INV_FEAT=f7_dinov2_g_224 PE_INV_OUT=vb224_inversion_v2dp PE_INV_KEEP="DP eps=64;DP eps=8" step s4dp s4_inversion.py
step milk_prep s11_milk10k.py prepare
PE_MILK_SPLIT_OUT=milk_split_v2 step milk_split s11_milk10k.py split --kinds dinov2_b_frozen,clip_b16_frozen,dinov2_b_lora,clip_b16_lora,dinov2_b_ft
PE_GC=1 PE_SEEDS=0 step vbsplit0 s22_vb_audit.py split
PE_S8_SUFFIX=_preds step s8 s8_vertibench_repro.py --seeds 0,1,2
PE_GC=1 PE_SEEDS=1,2 step vbsplit12 s22_vb_audit.py split
echo CHAIN_DONE
