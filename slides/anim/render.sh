# Render the manim scenes on a margaret node: 4K videos and SVG stills, copied into the deck's img/anim/.
# Usage, from margaret: SCENES="Shuffle" bash slides/anim/render.sh (default: every scene)
set -e
A=$(cd "$(dirname "$0")" && pwd)
S=$A/media/videos/tasks/2160p60/sections
D=$A/../html/img/anim
V=$A/media/stills
B=$HOME/.local/miniconda/envs/manim/bin
SCENES="${SCENES:-Shuffle TimeScales BikesToEEG}"
cd $A
for s in $SCENES; do rm -f $S/${s}_* $V/${s}_*; done
srun -c 8 --mem 16G -t 90 bash -c "$B/manim -qk --save_sections tasks.py $SCENES && $B/python stills.py $V $SCENES"
sleep 15  # NFS: the stills written on the compute node take a while to show on the login node
for s in $SCENES; do
  rm -f $D/${s}_*
  for f in $S/${s}_*.mp4; do
    n=$(basename $f .mp4)
    cp $f $D/$n.mp4
    cp $V/$n.svg $D/$n.svg
  done
done
