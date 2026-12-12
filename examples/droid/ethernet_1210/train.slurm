#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --output=/iris/u/tiangao/projects/openpi/examples/droid/ethernet_1210/logs/train-%j.log

set -euo pipefail
cd /iris/u/tiangao/projects/openpi
: "${SUBSET:?Set SUBSET to an Ethernet experiment subset}"
case "$SUBSET" in
    observabilitypct80|observabilitypct60|observabilitypct40|full|randompct80|randompct60|randompct40) ;;
    *) echo "Unexpected Ethernet subset: $SUBSET" >&2; exit 1 ;;
esac
case "$(hostname -s)" in
    iris-hgx-1|iris-hgx-2|iliad-hgx-1) ;;
    *) echo "Unexpected training node: $(hostname)" >&2; exit 1 ;;
esac
CONFIG="pi05_base_droid_ethernet_20261210_jointpos_franka_stats_${SUBSET}_low_mem_finetune"
mkdir -p examples/droid/ethernet_1210/locks
exec 9>"examples/droid/ethernet_1210/locks/${SUBSET}.lock"
flock -n 9

export HF_LEROBOT_HOME=/iris/u/jasonyan/ethernet-vla-2026-12-10/lerobot
export OPENPI_DATA_HOME=/iliad/u/tiangao/projects/openpi/data/openpi_cache
export HF_DATASETS_CACHE="/tmp/openpi-ethernet-hf-${UID}"
export PYTHONUNBUFFERED=1
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.9
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export USE_TF=0 TOKENIZERS_PARALLELISM=false

# Use the local package cache when available. A fresh checkout uses the installed .venv.
if [[ -f examples/robomimic/ycb_fork_v18/stage_runtime.py && -f data/fork_v18_pi05/runtime/python-cache.json ]]; then
    ETHERNET_RUNTIME=$(/usr/bin/python3 -m examples.robomimic.ycb_fork_v18.stage_runtime)
    export PYTHONPATH="$ETHERNET_RUNTIME${PYTHONPATH:+:$PYTHONPATH}"
fi
export PYTHONPATH="$PWD/src:$PWD/packages/openpi-client/src${PYTHONPATH:+:$PYTHONPATH}"

# Recheck this exact experiment, data provenance and pretrained assets on the allocated node.
JAX_PLATFORMS=cpu .venv/bin/python -u examples/droid/ethernet_1210/validate_data.py --preflight --subset "$SUBSET"
export JAX_PLATFORMS=cuda
.venv/bin/python -c 'import jax; print("Training devices:", jax.devices()); assert jax.default_backend() == "gpu"'
exec .venv/bin/python -u scripts/train.py "$CONFIG" --exp-name="$CONFIG" --resume
