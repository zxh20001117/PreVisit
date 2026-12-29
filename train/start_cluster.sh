#!/usr/bin/env bash
# Run once on each host, starting with rank 0. Submit the training job separately.
set -euo pipefail

nodes="${NUM_NODES:-${ACTOR_NODE_NUM:-1}}"
rank="${NODE_RANK:-}"
port="${RAY_PORT:-6379}"
dashboard_port="${RAY_DASHBOARD_PORT:-8265}"

die() { echo "$*" >&2; exit 2; }
[[ $nodes =~ ^[1-9][0-9]*$ ]] || die "NUM_NODES must be a positive integer."
if (( nodes == 1 )); then
    rank="${rank:-0}"
else
    [[ -n "$rank" ]] || die "Set NODE_RANK on each host (0 for the head)."
    [[ -n "${MASTER_ADDR:-}" ]] || die "Set MASTER_ADDR to the head node's private IPv4 address."
fi
[[ $rank =~ ^(0|[1-9][0-9]*)$ ]] && (( rank < nodes )) || die "NODE_RANK must be in [0, NUM_NODES)."
for value in "$port" "$dashboard_port"; do
    [[ $value =~ ^[1-9][0-9]{0,4}$ ]] && (( value <= 65535 )) || die "Invalid Ray port."
done
[[ $port != "$dashboard_port" ]] || die "Ray and dashboard ports must differ."

args=()
node_ip="${NODE_IP:-}"
if (( rank == 0 )); then
    if (( nodes > 1 )); then node_ip="$MASTER_ADDR"; fi
    args+=(--head --port="$port" --include-dashboard=true
           --dashboard-host=127.0.0.1 --dashboard-port="$dashboard_port")
else
    args+=(--address="$MASTER_ADDR:$port")
fi
if [[ -n "$node_ip" ]]; then args+=(--node-ip-address="$node_ip"); fi
if [[ -n "${GPUS_PER_NODE:-}" ]]; then
    [[ $GPUS_PER_NODE =~ ^[1-9][0-9]*$ ]] || die "GPUS_PER_NODE must be a positive integer."
    args+=(--num-gpus="$GPUS_PER_NODE")
fi
exec ray start "${args[@]}" "$@"
