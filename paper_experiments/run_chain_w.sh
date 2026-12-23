#!/bin/bash
# Chain W (WorldStrat, SPOT + Sentinel-2 L1C, three labels) on a fresh VM:  bash vbctl.sh launch chain 'bash run_chain_w.sh'
cd "$(dirname "$0")"
source chain_lib.sh
need aria2c aria2 pigz
pip install -q tifffile tenseal > /dev/null 2>&1
step ws_prep s15_worldstrat_sensors.py prepare
step ws_feat s15_worldstrat_sensors.py features
step ws_heads s15_worldstrat_sensors.py heads
step s13 s13_he_heads.py
echo CHAIN_DONE
