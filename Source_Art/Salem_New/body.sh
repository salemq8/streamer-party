#!/bin/bash
# body.sh [paint|uv]: everything after a change of the body: forms, topology, model, unwrapping, shade, paint (about 70 s; "uv": from the unwrapping on, "paint": only the texture)
cd /e/PogoCat/Source_Art/Salem_New; BL="/c/Program Files/Blender Foundation/Blender 5.1/blender.exe"; export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2; P="nice -n 8 py -3.12"; L=build/log; mkdir -p $L
fail(){ echo "FAILED at $1"; tail -12 $L/$1.log; exit 1; }
if [ "$1" != paint ]; then
  if [ "$1" != uv ]; then $P sal_body.py >$L/body.log 2>&1 || fail body; ./quad.sh "hoodie 5200 smooth=4 sym=1" "trousers 3400 smooth=2" >$L/quad.log 2>&1 || fail quad; $P sal_model.py >$L/model.log 2>&1 || fail model; fi
  nice -n 8 "$BL" -b --python-exit-code 3 --python sal_uv.py >$L/uv.log 2>&1 || fail uv
  (nice -n 8 "$BL" -b --python-exit-code 3 --python sal_ao.py -- Body >$L/ao_Body.log 2>&1; echo $? >$L/a.rc)& (nice -n 8 "$BL" -b --python-exit-code 3 --python sal_ao.py -- Head >$L/ao_Head.log 2>&1; echo $? >$L/b.rc)& wait; [ "$(cat $L/a.rc)$(cat $L/b.rc)" = 00 ] || fail ao_Body
fi
$P sal_paint_body.py >$L/paint.log 2>&1 || fail paint; grep -hE "^triangles|total|^saved" $L/model.log $L/paint.log | tail -2; echo BODY DONE
