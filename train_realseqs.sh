#!/bin/bash
set -e
cd -- "$(dirname -- "$0")/.."

# activate env

tag="realseqs"
seed=0

# # select penalty
# if [ $((SLURM_ARRAY_TASK_ID)) == 0 ]; then
#     C=0.1
# elif [ $((SLURM_ARRAY_TASK_ID)) == 1 ]; then
#     C=1.0
# else
C=10.0
# fi
data_path="/Users/suki/Projects/convex_opt/hsvm-relax/src/data/X_frac.npy"
label_path="/Users/suki/Projects/convex_opt/hsvm-relax/src/data/y_BV.npy"
# Each model uses the same sequence dataset.
for model in euclidean gd sdp moment; do
    extra=()
    if [[ "$model" == sdp || "$model" == moment ]]; then
        extra+=(--dump --refine)
    fi
    python3 src/train_realseqs.py --data_path "$data_path" --label_path "$label_path" \
        --seed "$seed" --model "$model" --C "$C" --tag "$tag" --verbose "${extra[@]}"
done
