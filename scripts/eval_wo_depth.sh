#!/usr/bin/env bash
exec bash "$(dirname -- "${BASH_SOURCE[0]}")/eval_bench.sh" wo_depth "$@"
