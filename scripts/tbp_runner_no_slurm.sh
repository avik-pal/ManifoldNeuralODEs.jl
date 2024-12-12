#!/bin/bash

# for seed in 1 123 12345
# do
#     for kind in "stabilized" "vanilla" "projected" "soft_constraints_vanilla" "soft_constraints_projected" "soft_constraints_stabilized"
#     do
#         julia --project=../ \
#             --color=no \
#             --startup-file=no \
#             --threads=32 \
#             ./experiments/two_body_problem.jl "$kind" --seed "$seed"
#     done
# done

# for seed in 123 12345
# do
#     for kind in "vanilla" "projected"
#     do
        # julia --project=../ \
        #     --color=no \
        #     --startup-file=no \
        #     --threads=32 \
        #     ./experiments/two_body_problem.jl "$kind" --seed "$seed"
#     done
# done

julia --project=../ \
      --color=no \
      --startup-file=no \
      --threads=32 \
      ./experiments/two_body_problem.jl "projected" --seed "111"

julia --project=../ \
      --color=no \
      --startup-file=no \
      --threads=32 \
      ./experiments/two_body_problem.jl "soft_constraints_projected" --seed "111"

julia --project=../ \
      --color=no \
      --startup-file=no \
      --threads=32 \
      ./experiments/two_body_problem.jl "soft_constraints_stabilized" --seed "1011"

julia --project=../ \
      --color=no \
      --startup-file=no \
      --threads=32 \
      ./experiments/two_body_problem.jl "soft_constraints_projected" --seed "1011"

julia --project=../ \
      --color=no \
      --startup-file=no \
      --threads=32 \
      ./experiments/two_body_problem.jl "vanilla" --seed "1011"
