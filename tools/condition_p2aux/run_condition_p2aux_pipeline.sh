#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="/home/wang.kui/proj/RTDETR/RTDETR_P2Aux"
PYTHON_BIN="/home/wang.kui/conda/envs/RTDETR/bin/python"
TORCHRUN_BIN="/home/wang.kui/conda/envs/RTDETR/bin/torchrun"

OFFICIAL_COCO_WEIGHT="/home/wang.kui/proj/RTDETR/RT-DETR_copy copy/rtdetrv2_r50vd_6x_coco_ema.pth"
COCO_P2AUX_WEIGHT="${PROJECT_ROOT}/output/rtdetrv2_r50vd_6x_coco_p2aux/best.pth"

C2_OFFICIAL_CFG="configs/rtdetrv2/visdrone/condition_p2aux/rtdetrv2_r50vd_visdrone_1024_c2_condition_p2aux_smallgate_a05_officialcoco_gpu0_bs4.yml"
C2_COCO_P2AUX_CFG="configs/rtdetrv2/visdrone/condition_p2aux/rtdetrv2_r50vd_visdrone_1024_c2_condition_p2aux_smallgate_a05_cocop2aux_ep22_gpu0_bs4.yml"
C4_OFFICIAL_CFG="configs/rtdetrv2/visdrone/condition_p2aux/rtdetrv2_r50vd_visdrone_1024_c4_condition_p2aux_scene_smallgate_a05_officialcoco_gpu0_bs4.yml"
C4_COCO_P2AUX_CFG="configs/rtdetrv2/visdrone/condition_p2aux/rtdetrv2_r50vd_visdrone_1024_c4_condition_p2aux_scene_smallgate_a05_cocop2aux_ep22_gpu0_bs4.yml"

C2_OFFICIAL_OUT="${PROJECT_ROOT}/output/visdrone_condition_p2aux/C2_smallgate_a05_officialcoco_gpu0_bs4"
C2_COCO_P2AUX_OUT="${PROJECT_ROOT}/output/visdrone_condition_p2aux/C2_smallgate_a05_cocop2aux_ep22_gpu0_bs4"
C4_OFFICIAL_OUT="${PROJECT_ROOT}/output/visdrone_condition_p2aux/C4_scene_smallgate_a05_officialcoco_gpu0_bs4"
C4_COCO_P2AUX_OUT="${PROJECT_ROOT}/output/visdrone_condition_p2aux/C4_scene_smallgate_a05_cocop2aux_ep22_gpu0_bs4"

usage() {
  cat <<'EOF'
Usage:
  bash tools/condition_p2aux/run_condition_p2aux_pipeline.sh <command> [gpu]

Commands:
  status
  check-c2-official [gpu]
  train-c2-official [gpu]
  tail-c2-official [gpu]
  stats-c2-official [gpu]
  pipeline-c2-official [gpu]

  check-c2-cocop2aux [gpu]
  train-c2-cocop2aux [gpu]
  tail-c2-cocop2aux [gpu]
  stats-c2-cocop2aux [gpu]

  check-c4-official [gpu]
  train-c4-official [gpu]
  tail-c4-official [gpu]
  stats-c4-official [gpu]

  check-c4-cocop2aux [gpu]
  train-c4-cocop2aux [gpu]
  tail-c4-cocop2aux [gpu]
  stats-c4-cocop2aux [gpu]

Notes:
  - This script launches training with screen -dmS, so it returns immediately.
  - It does not delete checkpoints.
  - Run check-* before train-* to verify config, shapes, and checkpoint loading.
EOF
}

require_file() {
  if [[ ! -f "$1" ]]; then
    echo "Missing file: $1" >&2
    exit 1
  fi
}

run_check() {
  local cfg="$1"
  local weight="$2"
  local gpu="$3"
  require_file "${PROJECT_ROOT}/${cfg}"
  require_file "${weight}"
  cd "${PROJECT_ROOT}"
  CUDA_VISIBLE_DEVICES="${gpu}" "${PYTHON_BIN}" \
    tools/condition_p2aux/check_condition_p2aux_forward.py \
    -c "${cfg}" \
    -t "${weight}" \
    --device cuda
}

launch_train() {
  local cfg="$1"
  local weight="$2"
  local gpu="$3"
  local port="$4"
  local session="$5"
  local log_file="$6"
  require_file "${PROJECT_ROOT}/${cfg}"
  require_file "${weight}"
  cd "${PROJECT_ROOT}"
  screen -dmS "${session}" bash -lc "cd '${PROJECT_ROOT}' && CUDA_VISIBLE_DEVICES=${gpu} PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True '${TORCHRUN_BIN}' --nproc_per_node=1 --master_port=${port} tools/train.py -c '${cfg}' -t '${weight}' --seed 42 --use-amp > '${log_file}' 2>&1"
  echo "Started screen session: ${session}"
  echo "Log file: ${PROJECT_ROOT}/${log_file}"
  echo "Use: screen -r ${session}"
}

run_stats() {
  local cfg="$1"
  local out_dir="$2"
  local gpu="$3"
  local stat_name="$4"
  local ckpt="${out_dir}/best.pth"
  require_file "${PROJECT_ROOT}/${cfg}"
  require_file "${ckpt}"
  cd "${PROJECT_ROOT}"
  CUDA_VISIBLE_DEVICES="${gpu}" "${PYTHON_BIN}" \
    tools/condition_p2aux/analyze_condition_p2aux_branch.py \
    -c "${cfg}" \
    -r "${ckpt}" \
    -o "${out_dir}/${stat_name}" \
    --device cuda
}

cmd="${1:-}"
gpu="${2:-0}"

case "${cmd}" in
  status)
    screen -ls || true
    nvidia-smi --query-gpu=index,memory.used,utilization.gpu,temperature.gpu,power.draw --format=csv,noheader,nounits
    ;;

  check-c2-official)
    run_check "${C2_OFFICIAL_CFG}" "${OFFICIAL_COCO_WEIGHT}" "${gpu}"
    ;;
  train-c2-official)
    launch_train "${C2_OFFICIAL_CFG}" "${OFFICIAL_COCO_WEIGHT}" "${gpu}" 7791 \
      "condition_p2aux_c2_official_gpu${gpu}_bs4" \
      "log_condition_p2aux_c2_official_gpu${gpu}_bs4.txt"
    ;;
  tail-c2-official)
    tail -f "${PROJECT_ROOT}/log_condition_p2aux_c2_official_gpu${gpu}_bs4.txt"
    ;;
  stats-c2-official)
    run_stats "${C2_OFFICIAL_CFG}" "${C2_OFFICIAL_OUT}" "${gpu}" "condition_p2aux_stats_full.json"
    ;;
  pipeline-c2-official)
    run_check "${C2_OFFICIAL_CFG}" "${OFFICIAL_COCO_WEIGHT}" "${gpu}"
    launch_train "${C2_OFFICIAL_CFG}" "${OFFICIAL_COCO_WEIGHT}" "${gpu}" 7791 \
      "condition_p2aux_c2_official_gpu${gpu}_bs4" \
      "log_condition_p2aux_c2_official_gpu${gpu}_bs4.txt"
    ;;

  check-c2-cocop2aux)
    run_check "${C2_COCO_P2AUX_CFG}" "${COCO_P2AUX_WEIGHT}" "${gpu}"
    ;;
  train-c2-cocop2aux)
    launch_train "${C2_COCO_P2AUX_CFG}" "${COCO_P2AUX_WEIGHT}" "${gpu}" 7792 \
      "condition_p2aux_c2_cocop2aux_gpu${gpu}_bs4" \
      "log_condition_p2aux_c2_cocop2aux_gpu${gpu}_bs4.txt"
    ;;
  tail-c2-cocop2aux)
    tail -f "${PROJECT_ROOT}/log_condition_p2aux_c2_cocop2aux_gpu${gpu}_bs4.txt"
    ;;
  stats-c2-cocop2aux)
    run_stats "${C2_COCO_P2AUX_CFG}" "${C2_COCO_P2AUX_OUT}" "${gpu}" "condition_p2aux_stats_full.json"
    ;;

  check-c4-official)
    run_check "${C4_OFFICIAL_CFG}" "${OFFICIAL_COCO_WEIGHT}" "${gpu}"
    ;;
  train-c4-official)
    launch_train "${C4_OFFICIAL_CFG}" "${OFFICIAL_COCO_WEIGHT}" "${gpu}" 7794 \
      "condition_p2aux_c4_official_gpu${gpu}_bs4" \
      "log_condition_p2aux_c4_official_gpu${gpu}_bs4.txt"
    ;;
  tail-c4-official)
    tail -f "${PROJECT_ROOT}/log_condition_p2aux_c4_official_gpu${gpu}_bs4.txt"
    ;;
  stats-c4-official)
    run_stats "${C4_OFFICIAL_CFG}" "${C4_OFFICIAL_OUT}" "${gpu}" "condition_p2aux_stats_full.json"
    ;;

  check-c4-cocop2aux)
    run_check "${C4_COCO_P2AUX_CFG}" "${COCO_P2AUX_WEIGHT}" "${gpu}"
    ;;
  train-c4-cocop2aux)
    launch_train "${C4_COCO_P2AUX_CFG}" "${COCO_P2AUX_WEIGHT}" "${gpu}" 7795 \
      "condition_p2aux_c4_cocop2aux_gpu${gpu}_bs4" \
      "log_condition_p2aux_c4_cocop2aux_gpu${gpu}_bs4.txt"
    ;;
  tail-c4-cocop2aux)
    tail -f "${PROJECT_ROOT}/log_condition_p2aux_c4_cocop2aux_gpu${gpu}_bs4.txt"
    ;;
  stats-c4-cocop2aux)
    run_stats "${C4_COCO_P2AUX_CFG}" "${C4_COCO_P2AUX_OUT}" "${gpu}" "condition_p2aux_stats_full.json"
    ;;

  *)
    usage
    exit 1
    ;;
esac
