#!/bin/bash

for seed in 1 123 12345
do
    # for kind in "vanilla" "projected" "stabilized" "soft_constraints_vanilla" "soft_constraints_projected" "soft_constraints_stabilized"
    for kind in "projected" "soft_constraints_projected"
    do
        julia --project=../ \
            --color=no \
            --startup-file=no \
            --threads=32 \
            ./experiments/two_body_problem.jl "$kind" --seed "$seed"
    done
done
