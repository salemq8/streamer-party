#!/bin/bash
# salem_import.sh [target folder] : brings the finished Salem (Source_Art/Salem_New) into the game: out/Salem.fbx -> <target>/Models, textures/Salem_{Body,Head,Eyes,Shoes}.png -> <target>/Textures. Default target: Assets/PogoCat of the working copy.
# All five or none: stops before it copies if a file is missing, or older than what it is made from (then export.sh, body.sh or head.sh has to run first), and compares the checksums afterwards. OLD_OK=1 in front only warns about the age (when it is known that the change does not touch that file). After this: Tools/salem_shots.sh -parts setup
S=/e/PogoCat/Source_Art/Salem_New; T="${1:-/e/PogoCat/StreamerParty_Unity_Dahoom/Assets/PogoCat}"; S="${SALEM_SRC:-$S}"; T="$(cygpath -u "$T")"; bad=0
no(){ echo "SALEM IMPORT FAILED: $1" >&2; bad=1; }; old(){ [ -n "$OLD_OK" ] && echo "WARNING: $1" >&2 || no "$1"; }
# file, folder in the project, what it is made from
LIST=("out/Salem.fbx|Models|build/model.npz build/uv.npz sal_build.py sal_pose.py sal_clips.py sal_seat.py"
      "textures/Salem_Body.png|Textures|build/model.npz build/uv.npz build/ao_Body.npy sal_paint_body.py"
      "textures/Salem_Head.png|Textures|build/uv_head.npz build/ao_Head.npy build/face.npz build/hair.npz sal_paint_head.py"
      "textures/Salem_Eyes.png|Textures|sal_paint_eyes.py"
      "textures/Salem_Shoes.png|Textures|sal_shoe.py")
for l in "${LIST[@]}"; do IFS='|' read -r f d from <<< "$l"
  [ -s "$S/$f" ] || { no "$f is missing"; continue; }
  for x in $from; do [ -e "$S/$x" ] || { no "$x is missing, $f cannot be checked"; continue; }; [ "$S/$x" -nt "$S/$f" ] && old "$f ($(date -r "$S/$f" '+%d.%m. %H:%M')) is older than $x ($(date -r "$S/$x" '+%d.%m. %H:%M'))"; done
  [ -d "$T/$d" ] || no "there is no folder $T/$d"
done
[ $bad = 0 ] || { echo "nothing was copied" >&2; exit 1; }
for l in "${LIST[@]}"; do IFS='|' read -r f d from <<< "$l"; n=$(basename "$f")
  cp -p "$S/$f" "$T/$d/$n" || no "$n could not be copied"; a=$(md5sum < "$S/$f"); b=$(md5sum < "$T/$d/$n"); [ "$a" = "$b" ] && echo "$d/$n  ${a%% *}" || no "$n in the project is not the one in Source_Art"
done
[ $bad = 0 ] || exit 1; echo "SALEM IMPORT DONE: 5 files in $T"
