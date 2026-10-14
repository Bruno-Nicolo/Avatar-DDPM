#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 ]]; then
    printf 'Uso: %s "prompt" seed\n' "$0" >&2
    exit 2
fi

project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$project_root"

output="$("$project_root/.venv/bin/python" -m avatar_diffusion.demo "$1" "$2")"
printf '%s\n' "$output"
exec open -a /System/Applications/Preview.app "$output"
