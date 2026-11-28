#!/bin/bash
# Run one python script from the queue; first argument is the script path.
tag=$(echo "$*" | sed "s|paper/experiments/||; s/.py//; s/--//g; s/ /_/g; s/,/-/g; s|/|-|g")
.venv/bin/python "$@" > "logs/$tag.log" 2>&1
rc=$?; echo "$(date +%H:%M:%S) $tag exit=$rc"
