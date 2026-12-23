#!/bin/bash
# Chain R3 (VertiBench): the revised inversion attacker of chain R1 for the remaining upload formats of Table 6.
# Per-party PCA bases differ between parties, so for the PCA rows the decoder keeps its learned per-party alignment and
# the linear decoder is fitted per party (s4, PE_INV_V2 with PE_INV_KEEP) -> vb224_inversion_v2b.json.
#   VB_SESSION=vr3 bash vbctl.sh launch chain 'bash run_chain_r3.sh'
cd "$(dirname "$0")"
source chain_lib.sh
prepare_vb torchgeo
step s3pack s3_baselines.py pack
step extract -c "import s12_vb224 as s; s.extract(['dinov2_g_224'])"
PE_INV_V2=1 PE_INV_EPOCHS=40 PE_INV_FEAT=f7_dinov2_g_224 PE_INV_OUT=vb224_inversion_v2b \
  PE_INV_KEEP="PCA-64;PCA-16;PCA-256;PCA-64, 4-bit;PCA-16, 4-bit;full, 8-bit;full, 4-bit;full, 1-bit" step s4 s4_inversion.py
echo CHAIN_DONE
