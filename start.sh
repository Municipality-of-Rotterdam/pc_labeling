#!/usr/bin/env bash
# Start the point cloud labeler in Docker (Linux, macOS, WSL).
#
#   ./start.sh [FOLDER] [--env FILE] [--port N]
#
#   FOLDER      your point clouds (default: DATA_DIR from .env, else the current folder).
#               It is mounted at the same path inside the container, so tile lists and
#               env files can use your own absolute paths.
#   --env FILE  settings for this run (KEY=VALUE lines, e.g. a dataset's labeler.env);
#               ${DATA_DIR} in it is the folder above. Read after .env.
#   --port N    port to open in the browser (default 9090).
#
# Then open the address it shows. Ctrl+C stops it. The app is (re)built when needed,
# unless IMAGE names a published image (see .env.example).
set -euo pipefail

repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"

folder="" env_file="" port=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --env)  env_file="${2:?--env needs a file}"; shift 2 ;;
        --port) port="${2:?--port needs a number}"; shift 2 ;;
        -h|--help) sed -n '2,14p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        -*)     echo "Unknown option: $1 (see ./start.sh --help)" >&2; exit 2 ;;
        *)      folder="$1"; shift ;;
    esac
done

if ! command -v docker >/dev/null 2>&1; then
    echo "Docker was not found. Install Docker (Desktop) first." >&2; exit 1
fi
if ! docker info >/dev/null 2>&1; then
    echo "Docker is not running. Start Docker, wait until it is ready, then run this again." >&2; exit 1
fi

# Settings: the repo's .env, then the folder, then --env (later wins).
save_from="${SAVE_DIR:+SAVE_DIR set in this shell}" before="${SAVE_DIR:-}"
set -a
# shellcheck disable=SC1091
[[ -f "$repo/.env" ]] && source "$repo/.env"
set +a
[[ "${SAVE_DIR:-}" != "$before" ]] && save_from="SAVE_DIR in $repo/.env"
folder="${folder:-${DATA_DIR:-$PWD}}"
if [[ ! -d "$folder" ]]; then
    echo "Folder not found: $folder" >&2; exit 2
fi
DATA_DIR="$(cd -- "$folder" && pwd -P)"
export DATA_DIR
if [[ -n "$env_file" ]]; then
    [[ -r "$env_file" ]] || { echo "Cannot read $env_file" >&2; exit 2; }
    before="${SAVE_DIR:-}"
    set -a
    # shellcheck disable=SC1090
    source "$env_file"
    set +a
    [[ "${SAVE_DIR:-}" != "$before" ]] && save_from="SAVE_DIR in $env_file"
fi
[[ -n "$port" ]] && export PORT="$port"
export PORT="${PORT:-9090}"
export DATA_MOUNT="$DATA_DIR"
export LABELER_UID="${LABELER_UID:-$(id -u)}" LABELER_GID="${LABELER_GID:-$(id -g)}"

echo "Point clouds: $DATA_DIR"
[[ -n "${SAVE_DIR:-}" ]] || save_from="default"
echo "Results:      ${SAVE_DIR:-$DATA_DIR/labels}  ($save_from)"
# IMAGE set: use that published image (downloaded the first time), else build here.
if [[ -n "${IMAGE:-}" ]]; then
    echo "App image:    $IMAGE"
    image_args=(--no-build --pull missing)
else
    image_args=(--build)
fi
echo "Starting… open http://localhost:$PORT once \"READY\" appears below (Ctrl+C stops the labeler)."
exec docker compose --project-directory "$repo" -f "$repo/docker-compose.yml" \
    --project-name "pc-labeling-$PORT" up "${image_args[@]}"
