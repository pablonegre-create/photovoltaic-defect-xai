#!/bin/bash
# One training run; arguments are passed to train_ref.py. Log name derived from the arguments.
tag=$(echo "$*" | sed "s/--//g; s/ /_/g; s|/|-|g")
.venv/bin/python paper/experiments/train_ref.py "$@" > "logs/$tag.log" 2>&1
rc=$?; echo "$(date +%H:%M:%S) $tag exit=$rc"
