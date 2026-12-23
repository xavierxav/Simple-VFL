# Shared by the run_chain*.sh: `source chain_lib.sh` from paper_experiments/.
L=/content/logs; mkdir -p $L /content/results
VB=/content/vb_raw/Vertibench.7z

step() {  # step NAME ARGS...: run python ARGS with its own log; returns python's exit code
  local n=$1; shift
  echo "$(date +%H:%M:%S) start $n"
  python -u "$@" > $L/$n.log 2>&1
  local rc=$?
  echo "$(date +%H:%M:%S) end $n (exit $rc)"
  return $rc
}

need() {  # need COMMAND PACKAGES...: install the packages if the command is missing
  which $1 > /dev/null || apt-get install -y -q "${@:2}" > /dev/null 2>&1
}

fetch_vb() {  # download the VertiBench archive (8.2 GB), resuming after failures
  mkdir -p /content/vb_raw
  for i in $(seq 1 30); do
    [ -f $VB ] && [ ! -f $VB.aria2 ] && break
    aria2c -q -x 16 -s 16 -k 8M -c --max-tries=50 --retry-wait=3 --timeout=30 --file-allocation=none -d /content/vb_raw -o Vertibench.7z \
      https://huggingface.co/datasets/xavvierxav/L1C_dataset/resolve/main/Vertibench.7z >> $L/aria.log 2>&1 || sleep 5
  done
}

prepare_vb() {  # prepare_vb [PIP PACKAGES...]: tools, archive
  need aria2c aria2
  need 7z p7zip-full
  [ $# = 0 ] || pip install -q "$@" > /dev/null 2>&1
  fetch_vb
  echo "$(date +%H:%M:%S) downloaded $(stat -c %s $VB)"
}
