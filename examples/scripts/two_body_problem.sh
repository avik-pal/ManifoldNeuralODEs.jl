#!/bin/bash

julia --startup-file=no --threads=12 --project=. \
    two_body_problem.jl \
    --cfg.model "snode" \
    --cfg.experiment_number=1 \
    --cfg.seed=1 > bash_logs/two_body_problem_snode_1.log &

julia --startup-file=no --threads=12 --project=. \
    two_body_problem.jl \
    --cfg.model "mnode" \
    --cfg.experiment_number=2 \
    --cfg.seed=1 > bash_logs/two_body_problem_mnode_1.log &

julia --startup-file=no --threads=12 --project=. \
    two_body_problem.jl \
    --cfg.model "node" \
    --cfg.experiment_number=3 \
    --cfg.seed=1 > bash_logs/two_body_problem_node_1.log &

wait

julia --startup-file=no --threads=12 --project=. \
    two_body_problem.jl \
    --cfg.model "snode" \
    --cfg.experiment_number=1 \
    --cfg.seed=123 > bash_logs/two_body_problem_snode_123.log &

julia --startup-file=no --threads=12 --project=. \
    two_body_problem.jl \
    --cfg.model "mnode" \
    --cfg.experiment_number=2 \
    --cfg.seed=123 > bash_logs/two_body_problem_mnode_123.log &

julia --startup-file=no --threads=12 --project=. \
    two_body_problem.jl \
    --cfg.model "node" \
    --cfg.experiment_number=3 \
    --cfg.seed=123 > bash_logs/two_body_problem_node_123.log &

wait

julia --startup-file=no --threads=12 --project=. \
    two_body_problem.jl \
    --cfg.model "snode" \
    --cfg.experiment_number=1 \
    --cfg.seed=12345 > bash_logs/two_body_problem_snode_12345.log &

julia --startup-file=no --threads=12 --project=. \
    two_body_problem.jl \
    --cfg.model "mnode" \
    --cfg.experiment_number=2 \
    --cfg.seed=12345 > bash_logs/two_body_problem_mnode_12345.log &

julia --startup-file=no --threads=12 --project=. \
    two_body_problem.jl \
    --cfg.model "node" \
    --cfg.experiment_number=3 \
    --cfg.seed=12345 > bash_logs/two_body_problem_node_12345.log &

wait
