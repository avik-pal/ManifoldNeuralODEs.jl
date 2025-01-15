#!/bin/bash

for kind in "stabilized" "vanilla" "projected" "soft_constraints_vanilla" "soft_constraints_projected" "soft_constraints_stabilized"
do
    julia --project=../experiments \
      --color=no \
      --startup-file=no \
      --threads=auto \
      ../experiments/two_body_problem.jl "$kind" --seed "1234"
done
