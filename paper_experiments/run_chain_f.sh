#!/bin/bash
# Chain F (fourth review, frontier controls, s24) on a fresh L4 VM:  VB_SESSION=simple-vfl-f bash vbctl.sh launch chain 'bash run_chain_f.sh'
#   B (first, small downloads): MILK10k PCA-k x bits grid with validation-selected points and the few-round logit head
#     (C = 7 logits per party) on the frozen DINOv2-B, CLIP-B, CLIP-L, DINOv2-g features      -> milk_frontier.json
#   A: VertiBench at 224 px, ImageNet ResNet-18 / ResNet-50 features, one-shot heads and the E7 grid -> vb224_controls_resnet.json
#   The VertiBench archive (8.2 GB) downloads in the background while B runs.
cd "$(dirname "$0")"
source chain_lib.sh
mkdir -p /content/scratch_out
if ! which aria2c > /dev/null || ! which 7z > /dev/null; then
  apt-get update -qq > $L/apt.log 2>&1
  apt-get install -y -q aria2 p7zip-full >> $L/apt.log 2>&1 || echo "$(date +%H:%M:%S) apt-get install failed (see apt.log)"
fi
pip uninstall -y -q torchao > /dev/null 2>&1  # the Colab image's torchao breaks recent peft (not needed here)
(
  fetch_vb
  echo "$(date +%H:%M:%S) VertiBench download finished" >> $L/aria.log
) &
DL=$!
# ---- B: MILK10k
step milk_prep s11_milk10k.py prepare
PE_OUT=/content/scratch_out step milk_feat s11_milk10k.py features --full-only --encoders dinov2_b,clip_b16,clip_l14,dinov2_g
step milk_frontier s24_frontier_controls.py milk --encoders dinov2_b,clip_b16,clip_l14,dinov2_g
# ---- A: VertiBench (s3pack verifies the archive size and resumes the download with curl if needed)
wait $DL
if [ -f $VB.aria2 ]; then  # aria2c gave up: the (sparse) file may have holes, let s3pack download it again from scratch
  echo "$(date +%H:%M:%S) incomplete aria2 download ($(stat -c %s $VB 2>/dev/null || echo 0) B), removed"
  rm -f $VB $VB.aria2
fi
echo "$(date +%H:%M:%S) VertiBench archive: $(stat -c %s $VB 2>/dev/null || echo missing) B"
step s3pack s3_baselines.py pack
step vb_resnet s24_frontier_controls.py vb --encoders resnet18_in1k_224,resnet50_in1k_224
echo CHAIN_DONE
