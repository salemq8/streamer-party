#!/bin/bash
# salem_shots.sh [-parts turn,far,poses,round,shoes,faces,setup] [-views "000 045"] [-poses "Wave@0.08+Smile"] [-zoom 2] [-lift 0.09] [-mat "body=0.78,0.58"] [-out E:/...] -> pictures of the Salem prefab with the shader and light of the game, framed like the drawings, in Tests/salem2/engine, no window. "-parts setup,turn" imports Models/Salem.fbx and makes the prefab first
mkdir -p /e/PogoCat/Tests/salem2/tmp /e/PogoCat/Tests/salem2/engine; export TMP="E:\\PogoCat\\Tests\\salem2\\tmp" TEMP="E:\\PogoCat\\Tests\\salem2\\tmp"; L=/e/PogoCat/Tools/salem_shots.log
nice -n 10 "/c/Program Files/Unity/Hub/Editor/6000.5.3f1/Editor/Unity.exe" -batchmode -quit -projectPath "E:\\PogoCat\\StreamerParty_Unity_Dahoom" -executeMethod PogoCat.EditorTools.SalemShots.Run "$@" -out "E:/PogoCat/Tests/salem2/engine" -logFile "$(cygpath -w $L)"
c=$?; echo "unity exit $c"; grep -E "error CS|Exception|^\[PC\]" "$L" | awk '!s[$0]++' | head -16; grep -A6 "Exception" "$L" | head -12; exit $c
