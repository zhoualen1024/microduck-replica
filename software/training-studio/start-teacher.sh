#!/bin/sh
set -eu
cd "$(dirname "$0")"

if [ ! -x ../training/.venv-teacher/bin/python ]; then
    if ! command -v uv >/dev/null 2>&1; then
        printf '%s\n' '首次启动需要 uv，请先安装 uv。' >&2
        exit 1
    fi
    (cd ../training && UV_PROJECT_ENVIRONMENT=.venv-teacher uv sync --frozen)
fi

exec ../training/.venv-teacher/bin/python teacher.py
