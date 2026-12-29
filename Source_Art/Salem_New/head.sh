#!/bin/bash
# head.sh [skin] : rebuilds the head step by step (skin: also the skin mesh)
cd "$(dirname "$0")"
if [ "$1" = skin ]; then (py -3.12 sal_head.py && ./quad.sh "head 3400 sym=1 smooth=5" && py -3.12 sal_refine.py) || exit 1; fi
(py -3.12 sal_hair.py && py -3.12 sal_uvhead.py) & (if [ "$1" = skin ]; then py -3.12 sal_face.py; fi) & wait; py -3.12 sal_paint_head.py
