#!/bin/bash
# Chain R1 (answers to the second review, VertiBench) on a fresh VM:  VB_SESSION=vr1 bash vbctl.sh launch chain 'bash run_chain_r1.sh'
#   revised inversion attacker (s4 with PE_INV_V2: shared decoder, AdamW, 40 epochs, attacker-side normalisation of the
#   perturbed uploads, closed-form linear decoder, per-location re-identification) and the ridge head with the party
#   scaling (per coordinate or per block) chosen on validation (s13, ridge_sel).
cd "$(dirname "$0")"
source chain_lib.sh
prepare_vb tenseal torchgeo
step s3pack s3_baselines.py pack
step extract -c "import s12_vb224 as s; s.extract(['dinov2_g_224', 'clip_l14_224'])"
PE_INV_V2=1 PE_INV_EPOCHS=40 PE_INV_FEAT=f7_dinov2_g_224 PE_INV_OUT=vb224_inversion_v2 step s4 s4_inversion.py
PE_HE_HEADS=ridge_sel PE_HE_NOCOST=1 PE_HE_OUT=he_heads_r_vb.json PE_MILK=/content/none PE_HE_DS=/content/none step s13 s13_he_heads.py
echo CHAIN_DONE
