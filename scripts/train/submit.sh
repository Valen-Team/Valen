#!/usr/bin/env bash
set -euo pipefail
VALEN_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$VALEN_ROOT/scripts/train/cluster_env.sh"
VALEN_GPUS="${VALEN_GPUS:-1}"
VALEN_TIMEOUT="${VALEN_TIMEOUT:-1800}"
VALEN_NAME="${VALEN_RUN_NAME:-valen-train-$(date -u +%Y%m%d-%H%M%S)-$(od -An -N4 -tx1 /dev/urandom | tr -d ' ')}"
VALEN_LOG_DIR="$VALEN_ROOT/artifacts/jobs/$VALEN_NAME"
mkdir -p "$VALEN_LOG_DIR"
# Default to one GPU; larger runs can explicitly set VALEN_GPUS.
"$RJOB_BIN" submit --name="$VALEN_NAME" --gpu="$VALEN_GPUS" --cpu="$((VALEN_GPUS * 4))" --memory="$((VALEN_GPUS * 49152))" \
  --charged-group="$RJOB_CHARGED_GROUP" --namespace="$RJOB_NAMESPACE" --private-machine="$RJOB_PRIVATE_MACHINE" \
  ${VALEN_MOUNT_ARGS[@]+"${VALEN_MOUNT_ARGS[@]}"} --image="$RJOB_IMAGE" \
  --restart-policy=never --auto-restart=false -P 1 --host-network=false \
  -e VALEN_GPUS="$VALEN_GPUS" \
  ${VALEN_WORKER_ENV[@]+"${VALEN_WORKER_ENV[@]}"} \
  -- timeout "$VALEN_TIMEOUT" bash "$VALEN_ROOT/scripts/train/entry.sh" "$VALEN_LOG_DIR" "$@" \
  2>&1 | tee "$VALEN_LOG_DIR/submit.log"
VALEN_ID="$(awk '/created rjob_name:/ {print $NF}' "$VALEN_LOG_DIR/submit.log" | tail -n 1)"
test -n "$VALEN_ID"
printf '%s\n' "$VALEN_ID" > "$VALEN_LOG_DIR/job_id"
printf 'Job: %s\nLogs: %s\n' "$VALEN_ID" "$VALEN_LOG_DIR"
