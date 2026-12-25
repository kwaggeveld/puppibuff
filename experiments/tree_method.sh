#!/bin/bash
# Run every tree_method.py benchmark in sequence and summarise.

set -e

N_EVENTS=${1:-500000}
N_SEEDS=${2:-1}

for (( seed = 0; seed < N_SEEDS; ++seed )); do
    for method in exact hist256 hist1k hist4k hist16k hist64k; do
        uv run python experiments/tree_method.py "$method" "$N_EVENTS" "$seed"
    done
done

uv run python experiments/tree_method.py summary