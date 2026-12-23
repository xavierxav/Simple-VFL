#!/bin/bash
# Chain R4: inversion of the CLIP-L uploads with a public, generic decoder (Stable unCLIP 2.1 small), on VertiBench and
# MILK10k, and party-side transforms of the upload against it (s20_generic_inversion.py) -> generic_inversion.json.
#   VB_SESSION=vr4 bash vbctl.sh launch chain 'bash run_chain_r4.sh'
cd "$(dirname "$0")"
source chain_lib.sh
prepare_vb torchgeo
step s3pack s3_baselines.py pack
step extract -c "import s12_vb224 as s; s.extract(['clip_l14_224'])"
step milk_prepare -c "import s11_milk10k as m; m.prepare()"
# the public decoder needs diffusers; keep the preinstalled one if it imports, otherwise a pinned version
python -c "from diffusers import StableUnCLIPImg2ImgPipeline" > /dev/null 2>&1 || pip install -q "diffusers==0.31.0" > $L/pip.log 2>&1
python -c "from diffusers import StableUnCLIPImg2ImgPipeline; import transformers, diffusers; print('diffusers', diffusers.__version__, 'transformers', transformers.__version__)" >> $L/pip.log 2>&1 \
  || pip install -q -U diffusers "huggingface-hub<1.0" >> $L/pip.log 2>&1
step gi_vb s20_generic_inversion.py vb
step gi_milk s20_generic_inversion.py milk
step gi_defences s20_generic_inversion.py defences
echo CHAIN_DONE
