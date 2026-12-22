#!/usr/bin/env bash
# Zero-daemon 1-command launcher for Aegis-MI (macOS Bash 3.2+ / Linux): .venv -> uvx -> rootless Podman
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

LOCAL_ARGS=("$@")
if [[ ${#LOCAL_ARGS[@]} -eq 0 ]]; then
  LOCAL_ARGS=(serve --host 127.0.0.1 --port 8787)
fi

if [[ -x "$SCRIPT_DIR/.venv/bin/aegis-mi" ]]; then
  exec "$SCRIPT_DIR/.venv/bin/aegis-mi" "${LOCAL_ARGS[@]}"
fi

if command -v uvx >/dev/null 2>&1; then
  exec uvx --from "$SCRIPT_DIR" aegis-mi "${LOCAL_ARGS[@]}"
fi

if command -v podman >/dev/null 2>&1; then
  IMAGE="${AEGIS_OCI_IMAGE:-localhost/aegis-mi:latest}"
  if ! podman image exists "$IMAGE"; then
    podman build -f "$SCRIPT_DIR/Containerfile" -t "$IMAGE" "$SCRIPT_DIR"
  fi
  PORT_ARGS=()
  PODMAN_ARGS=()
  if [[ $# -eq 0 ]]; then
    # Default 0-arg launch uses Containerfile CMD ["serve", "--host", "0.0.0.0", "--port", "8787"]
    PORT_ARGS=(-p 127.0.0.1:8787:8787)
  elif [[ "$1" == "serve" ]]; then
    shift
    HOST_PORT="8787"
    HAS_HOST=0
    SERVE_EXTRA=()
    while [[ $# -gt 0 ]]; do
      if [[ "$1" == "--port" && $# -ge 2 ]]; then
        HOST_PORT="$2"
        SERVE_EXTRA+=("--port" "$2")
        shift 2
      elif [[ "$1" == "--host" && $# -ge 2 ]]; then
        HAS_HOST=1
        HVAL="$2"
        [[ "$HVAL" == "127.0.0.1" ]] && HVAL="0.0.0.0"
        SERVE_EXTRA+=("--host" "$HVAL")
        shift 2
      else
        SERVE_EXTRA+=("$1")
        shift
      fi
    done
    PORT_ARGS=(-p "127.0.0.1:${HOST_PORT}:${HOST_PORT}")
    PODMAN_ARGS=(serve)
    [[ "$HAS_HOST" -eq 0 ]] && PODMAN_ARGS+=(--host 0.0.0.0)
    PODMAN_ARGS+=(${SERVE_EXTRA[@]+"${SERVE_EXTRA[@]}"})
  else
    PODMAN_ARGS=("$@")
  fi
  exec podman run --rm --read-only \
    --security-opt=no-new-privileges \
    --cap-drop=ALL \
    ${PORT_ARGS[@]+"${PORT_ARGS[@]}"} \
    "$IMAGE" ${PODMAN_ARGS[@]+"${PODMAN_ARGS[@]}"}
fi

echo "aegis-mi error: install .venv, uv/uvx, or rootless podman to run Aegis-MI." >&2
exit 1
