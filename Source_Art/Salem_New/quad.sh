#!/bin/bash
# quad.sh "part faces [smooth=4] [sym=1]" ... -> topology of the named parts, side by side
cd "$(dirname "$0")"; BL="/c/Program Files/Blender Foundation/Blender 5.1/blender.exe"
for a in "$@"; do set -- $a; nice -n 10 "$BL" -b --python quad.py -- "$@" > build/quad_$1.log 2>&1 & done; wait; for a in build/quad_*.log; do :; done
