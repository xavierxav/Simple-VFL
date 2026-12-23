#!/bin/bash
# Chain R5: Stable unCLIP-L adapted to the domain with public images, and best-of-4 sampling (s21) -> generic_inversion_ft.json.
# Meant to follow chain R4 on the same VM (waits for it, reuses its cache); on a fresh VM it prepares the cache itself.
#   VB_SESSION=vr4 bash vbctl.sh launch chain2 'bash run_chain_r5.sh'
cd "$(dirname "$0")"
source chain_lib.sh
mkdir -p /content/scratch_out
if [ -f $L/chain.log ]; then
  until grep -qx CHAIN_DONE $L/chain.log; do sleep 30; done
  echo "$(date +%H:%M:%S) chain R4 done"
fi
if [ ! -f /content/cache/vb/f7_clip_l14_224_train.npy ]; then
  prepare_vb torchgeo
  step s3pack s3_baselines.py pack
  step extract -c "import s12_vb224 as s; s.extract(['clip_l14_224'])"
fi
python -c "from diffusers import StableUnCLIPImg2ImgPipeline" > /dev/null 2>&1 || pip install -q "diffusers==0.31.0" >> $L/pip.log 2>&1
PE_OUT=/content/scratch_out PE_FT_SMOKE=1 step ft_smoke s21_unclip_domain.py
if grep -q '"fine-tuned, best of' /content/scratch_out/generic_inversion_ft_smoke.json 2> /dev/null; then
  PE_FT_MINUTES=60 step ft s21_unclip_domain.py
else
  echo "smoke test failed, see $L/ft_smoke.log"
fi
echo CHAIN_DONE
