#!/bin/bash
# Salem: model + poses -> the FBX and out/Salem.blend, then the check of the finished files. About a minute.
#   ./export.sh [target.fbx] [pics]      default out/Salem.fbx; pics = also render the sheets into E:/PogoCat/Tests/salem2/fbx
# Everything is read fresh (build/, textures/, sal_pose.py, sal_clips.py, sal_seat.py): run it again whenever one of them has changed. Nothing is copied into the Unity project.
cd "$(dirname "$0")" || exit 1; BL="/c/Program Files/Blender Foundation/Blender 5.1/blender.exe"; T="${1:-out/Salem.fbx}"; mkdir -p out E:/PogoCat/Tests/salem2/fbx/tmp "$(dirname "$T")"; T="$(cygpath -am "$T")"; P=0; [ "$2" = pics ] && P=1; export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1
# four processors and low priority: the PC is in use
PIN='import ctypes as c,subprocess,sys; k=c.WinDLL("kernel32"); k.GetCurrentProcess.restype=c.c_void_p; k.SetProcessAffinityMask.argtypes=[c.c_void_p,c.c_size_t]; assert k.SetProcessAffinityMask(k.GetCurrentProcess(),15); sys.exit(subprocess.run(sys.argv[1:]).returncode)'
low(){ nice -n 10 py -3.12 -c "$PIN" "$@"; }; fail(){ echo "EXPORT FAILED: $1 (whole text: Salem_New/out/$2)"; tail -15 "out/$2"; exit 1; }
low py -3.12 sal_build.py >out/1_bake.log 2>&1 || fail "poses" 1_bake.log; grep -E "^(clip|BAKED)" out/1_bake.log
low "$(cygpath -w "$BL")" -b --python-exit-code 3 --python sal_build.py -- "$T" >out/2_blender.log 2>&1 && grep -q "^BLEND" out/2_blender.log || fail "Blender" 2_blender.log; grep -E "^(triangles|far mesh|bones that|FBX E|BLEND)" out/2_blender.log
# Blender writes the Windows account name into the file: out with it, the length stays the same
"$(dirname "$BL")/5.1/python/bin/python.exe" -I ../../Tools/blend_clean.py <out/Salem.blend >out/clean.tmp && [ "$(wc -c <out/clean.tmp)" -gt 1000000 ] && mv out/clean.tmp out/Salem.blend || fail "cleaning the .blend" 2_blender.log
low py -3.12 chk_fbx.py "$T" pics=$P >out/3_check.log 2>&1; r=$?; grep -E "^(BAD|LARGEST|NOTE)" out/3_check.log; [ $r = 0 ] && { echo "DONE, everything checked: $T"; exit 0; }; [ $r = 4 ] && { echo "WRITTEN BUT NOT GOOD, see BAD above: $T"; exit 4; }; fail "check" 3_check.log
