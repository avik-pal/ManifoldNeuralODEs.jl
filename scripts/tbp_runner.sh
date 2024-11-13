#!/bin/bash

for seed in 1 #  123 12345
do
    for kind in "vanilla" "projected" "stabilized" "soft_constraints_vanilla" "soft_constraints_projected" "soft_constraints_stabilized"
    do
        sbatch \
            --job-name="two-body-problem-$kind-$seed" \
            --output="../slurm_logs/two_body_problem/$kind-$seed-%j.txt" \
            two_body_problem.sh $kind $seed
    done
done
