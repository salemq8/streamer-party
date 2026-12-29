#!/bin/bash
# all.sh [pics]: Salem from the first form to the finished FBX (about 5 minutes): shoes, hands with the watch and the head beside each other, then body, shade, paint, export, check
cd "$(dirname "$0")" || exit 1; export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1; L=build/log; mkdir -p $L; s=$SECONDS
step(){ n=$1; shift; if "$@" >$L/$n.log 2>&1 && ! grep -q Traceback $L/$n.log; then echo "$n $((SECONDS-s)) s"; else echo "FAILED at $n"; tail -12 $L/$n.log; touch $L/failed; return 1; fi; }
hands(){ py -3.12 sal_hand.py && py -3.12 sal_watch.py; }
rm -f $L/failed; step shoe nice -n 8 py -3.12 sal_shoe.py & (renice -n 8 $BASHPID >/dev/null 2>&1; step hands hands) & step head nice -n 8 bash head.sh skin & wait; [ -e $L/failed ] && exit 1
step body_all bash body.sh || exit 1; step ph nice -n 8 py -3.12 sal_paint_head.py || exit 1; bash export.sh out/Salem.fbx $1; echo "export exit $? after $((SECONDS-s)) s"
