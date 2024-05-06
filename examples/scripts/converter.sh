#!/bin/bash

julia --startup-file=no --threads=12 --project=. \
    converter.jl \
    --cfg.model "snode" \
    --cfg.experiment_number=1 \
    --cfg.seed=1 > bash_logs/converter_snode_1.log 2>&1 &

julia --startup-file=no --threads=12 --project=. \
    converter.jl \
    --cfg.model "mnode" \
    --cfg.experiment_number=2 \
    --cfg.seed=1 > bash_logs/converter_mnode_1.log 2>&1 &

julia --startup-file=no --threads=12 --project=. \
    converter.jl \
    --cfg.model "node" \
    --cfg.experiment_number=3 \
    --cfg.seed=1 > bash_logs/converter_node_1.log 2>&1 &

wait

julia --startup-file=no --threads=12 --project=. \
    converter.jl \
    --cfg.model "snode" \
    --cfg.experiment_number=1 \
    --cfg.seed=123 > bash_logs/converter_snode_123.log 2>&1 &

julia --startup-file=no --threads=12 --project=. \
    converter.jl \
    --cfg.model "mnode" \
    --cfg.experiment_number=2 \
    --cfg.seed=123 > bash_logs/converter_mnode_123.log 2>&1 &

julia --startup-file=no --threads=12 --project=. \
    converter.jl \
    --cfg.model "node" \
    --cfg.experiment_number=3 \
    --cfg.seed=123 > bash_logs/converter_node_123.log 2>&1 &

wait

julia --startup-file=no --threads=12 --project=. \
    converter.jl \
    --cfg.model "snode" \
    --cfg.experiment_number=1 \
    --cfg.seed=12345 > bash_logs/converter_snode_12345.log 2>&1 &

julia --startup-file=no --threads=12 --project=. \
    converter.jl \
    --cfg.model "mnode" \
    --cfg.experiment_number=2 \
    --cfg.seed=12345 > bash_logs/converter_mnode_12345.log 2>&1 &

julia --startup-file=no --threads=12 --project=. \
    converter.jl \
    --cfg.model "node" \
    --cfg.experiment_number=3 \
    --cfg.seed=12345 > bash_logs/converter_node_12345.log 2>&1 &

wait
