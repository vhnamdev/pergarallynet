#!/bin/bash
# Re-render the 16 traced MuJoCo episodes with the realistic scene, then concatenate them.
ROOT=$(cd "$(dirname "$0")/../.." && pwd); V=$ROOT/video; S=$ROOT/video/mujoco-src
export PYTHONPATH=$ROOT MUJOCO_GL=egl OMP_NUM_THREADS=1
ls $V/mujoco/traces/*.pkl | xargs -P ${JOBS:-2} -I{} sh -c 'b=$(basename {} .pkl); [ -f '$V'/mujoco-real/$b.mp4 ] || python3 '$S'/render_real_case.py {} '$V'/mujoco-real/$b.mp4 && echo done $b'
ls $V/mujoco-real/[0-9]*.mp4 | sed "s/.*/file '&'/" > $V/mujoco-real/list.txt
ffmpeg -y -loglevel error -f concat -safe 0 -i $V/mujoco-real/list.txt -c copy $V/mujoco-real/all-16-cases.mp4 && echo MONTAGE_DONE
