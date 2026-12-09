#!/usr/bin/env bash
# Run a command inside the shared, resource-capped background slice for vbrotli development work.
#
# All background builds and tests share ONE systemd user slice (vbrotli-bg.slice) capped at
# 12 GiB RAM (no swap) and 8 CPUs, at low CPU/IO priority, so the workstation stays usable.
#
# GPU access (anything that creates a Vulkan device):
#   --lvp   run on lavapipe (CPU Vulkan). Required for new/unverified shaders. Never touches the real GPU.
#   --gpu   run on the real RX 9060 XT, UNRESTRICTED (user decision 2026-12-07): normal CPU priority, no CPU quota,
#           no device-memory cap (VBR_MAX_VRAM_MB unset/0 unless the caller sets it); still waits for the global
#           GPU lock so concurrent agents' GPU runs are serialized.
#   --bench like --gpu (global GPU lock, real GPU) but for the FINAL benchmark runs only, which the user
#           approved: normal CPU priority (nice 0), no CPU quota, default CPU/IO weight, its own slice
#           vbrotli-bench.slice (12 GiB RAM, no swap), VBR_MAX_VRAM_MB default 8192. Run it only while no
#           other agent is building or testing, so timings are representative.
#   (neither) CPU-only work such as builds: VK_DRIVER_FILES is pointed at lavapipe anyway, so a stray
#           Vulkan program can never reach the real GPU by accident.
#
# Usage: scripts/res_run.sh [--lvp|--gpu|--bench] [--] command args...
set -euo pipefail

SLICE=vbrotli-bg.slice
BENCH_SLICE=vbrotli-bench.slice
LOCK="${XDG_RUNTIME_DIR:-/tmp}/vbrotli-gpu.lock"
LVP=/usr/share/vulkan/icd.d/lvp_icd.json
RADEON=/usr/share/vulkan/icd.d/radeon_icd.json

mode=cpu
while [[ $# -gt 0 ]]; do
  case "$1" in
    --lvp) mode=lvp; shift ;;
    --gpu) mode=gpu; shift ;;
    --bench) mode=bench; shift ;;
    --) shift; break ;;
    *) break ;;
  esac
done
[[ $# -gt 0 ]] || { echo "usage: $0 [--lvp|--gpu] [--] command..." >&2; exit 2; }

# (Re)apply the slice limits every time (runtime only, not persisted).
systemctl --user set-property --runtime "$SLICE" MemoryMax=12G MemorySwapMax=0 CPUQuota=800% \
  CPUWeight=20 IOWeight=20 >/dev/null 2>&1 || true

systemctl --user set-property --runtime "$BENCH_SLICE" MemoryMax=12G MemorySwapMax=0 >/dev/null 2>&1 || true

envs=(--setenv=HOME="$HOME" --setenv=PATH="$PATH" --setenv=LP_NUM_THREADS=8)
for v in VBR_SILESIA_DIR VBR_WEB_DIR VBR_MATCH_DIR VBR_PROD_DIR VBR_SHADER_DIR VBR_NO_VALIDATION VBR_DEVICE_INDEX VBR_LOG_SUBMIT_MS VBR_ABORT_SUBMIT_MS VBR_PROGRESS_SEC VBR_VALIDATION VBR_PIPELINE_CACHE VBR_NO_MEMORY_BUDGET VBR_SUBMIT_SYNC VBR_QUEUE_DEPTH; do
  [[ -n "${!v:-}" ]] && envs+=(--setenv="$v=${!v}")
done

case "$mode" in
  cpu|lvp) envs+=(--setenv=VK_DRIVER_FILES="$LVP" --setenv=VBR_MAX_VRAM_MB="${VBR_MAX_VRAM_MB:-4096}") ;;
  gpu)
    envs+=(--setenv=VK_DRIVER_FILES="$RADEON" --setenv=VBR_MAX_VRAM_MB="${VBR_MAX_VRAM_MB:-0}")
    ;;
  bench) envs+=(--setenv=VK_DRIVER_FILES="$RADEON" --setenv=VBR_MAX_VRAM_MB="${VBR_MAX_VRAM_MB:-8192}") ;;
esac

if [[ "$mode" == bench || "$mode" == gpu ]]; then
  run=(systemd-run --user --scope --quiet --collect --slice="$BENCH_SLICE" --nice=0 "${envs[@]}"
       --working-directory="$PWD" -- "$@")
else
  run=(systemd-run --user --scope --quiet --collect --slice="$SLICE" --nice=10 -p IOWeight=20 "${envs[@]}"
       --working-directory="$PWD" -- "$@")
fi

if [[ "$mode" == gpu || "$mode" == bench ]]; then
  exec flock "$LOCK" "${run[@]}"
else
  exec "${run[@]}"
fi
