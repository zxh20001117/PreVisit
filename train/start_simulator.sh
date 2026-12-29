#!/usr/bin/env bash
# Run in the foreground for a shared proxy, or source from the single-node launcher.
set -euo pipefail

stop_previsit_services() {
    local pid
    for pid in "${previsit_pids[@]}"; do kill "$pid" 2>/dev/null || true; done
    for pid in "${previsit_pids[@]}"; do wait "$pid" 2>/dev/null || true; done
}

wait_for_previsit() {
    local pid=$1 url=$2 deadline=$((SECONDS + ${SERVICE_STARTUP_TIMEOUT:-60}))
    while kill -0 "$pid" 2>/dev/null && (( SECONDS < deadline )); do
        if curl --noproxy '*' -fs --max-time 2 "$url" >/dev/null; then return 0; fi
        sleep 1
    done
    echo "Service failed to start at $url" >&2
    return 1
}

start_previsit_services() {
    local root config simulator settings addresses simulator_port proxy_host proxy_port
    root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
    config="${TOOL_PROXY_CONFIG:-$root/configs/proxy/simulator.json}"
    simulator="${SIMULATOR_PATH:-$root/simulator}"
    settings="${SIMULATOR_CONFIG:-$simulator/patient_simulator/simulator.yaml}"
    [[ $config == /* ]] || config="$PWD/$config"
    [[ $settings == /* ]] || settings="$PWD/$settings"
    [[ -f "$settings" ]] || { echo "Missing simulator settings: $settings" >&2; return 1; }

    addresses="$(PYTHONPATH="$root" python3 - "$config" "$1" <<'PY'
import socket
import sys
from urllib.parse import urlsplit
from api_proxy.config import load_config

cfg = load_config(sys.argv[1])
url = urlsplit(cfg.user_simulator_url)
if url.hostname not in {"localhost", "127.0.0.1"} or url.scheme != "http" or url.path != "/simulate":
    sys.exit("Set user_simulator_url to a local HTTP /simulate endpoint.")
host = socket.gethostbyname(cfg.host)
if host == "0.0.0.0":
    sys.exit("Bind the proxy to a specific address with PREVISIT_PROXY_HOST.")
if sys.argv[2] == "local" and host != "127.0.0.1":
    sys.exit("Start a shared proxy separately and set PREVISIT_TOOL_PROXY_URL.")
port = url.port if url.port is not None else 80
if port == cfg.port or not all(0 < p <= 65535 for p in (port, cfg.port)):
    sys.exit("Configure two distinct service ports.")
for address in (("127.0.0.1", port), (host, cfg.port)):
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(address)
        except OSError as exc:
            sys.exit(f"Cannot bind {address[0]}:{address[1]}: {exc}")
print(port, host, cfg.port)
PY
)"
    read -r simulator_port proxy_host proxy_port <<<"$addresses"
    PREVISIT_TOOL_PROXY_URL="http://$proxy_host:$proxy_port"
    previsit_pids=()
    trap stop_previsit_services EXIT
    trap 'exit 130' INT
    trap 'exit 143' TERM
    (
        cd "$simulator"
        export PATIENT_SIMULATOR_CONFIG="$settings"
        exec python3 "$root/reward/llm_config.py" --proxy-config "$config" \
            --simulator-command python3 -m uvicorn patient_simulator.api:app \
            --host 127.0.0.1 --port "$simulator_port"
    ) &
    previsit_pids+=("$!")
    wait_for_previsit "$!" "http://127.0.0.1:$simulator_port/healthz"
    PREVISIT_PROXY_HOST="$proxy_host" PYTHONPATH="$root" \
        python3 -u -m api_proxy.server --config "$config" &
    previsit_pids+=("$!")
    wait_for_previsit "$!" "$PREVISIT_TOOL_PROXY_URL/health"
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    start_previsit_services standalone
    echo "Ready. In the training shell, export PREVISIT_TOOL_PROXY_URL=$PREVISIT_TOOL_PROXY_URL"
    wait -n "${previsit_pids[@]}"
    echo "A service stopped unexpectedly." >&2
    exit 1
fi
