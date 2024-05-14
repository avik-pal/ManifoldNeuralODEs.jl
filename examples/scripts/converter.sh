#!/bin/bash

julia --startup-file=no --threads=16 --project=. \
    converter.jl \
    --cfg.model "snode" \
    --cfg.experiment_number=1 \
    --cfg.seed=1 &

julia --startup-file=no --threads=16 --project=. \
    converter.jl \
    --cfg.model "mnode" \
    --cfg.experiment_number=2 \
    --cfg.seed=1 &

julia --startup-file=no --threads=16 --project=. \
    converter.jl \
    --cfg.model "node" \
    --cfg.experiment_number=3 \
    --cfg.seed=1 &

wait

julia --startup-file=no --threads=16 --project=. \
    converter.jl \
    --cfg.model "snode" \
    --cfg.experiment_number=1 \
    --cfg.seed=123 &

julia --startup-file=no --threads=16 --project=. \
    converter.jl \
    --cfg.model "mnode" \
    --cfg.experiment_number=2 \
    --cfg.seed=123 &

julia --startup-file=no --threads=16 --project=. \
    converter.jl \
    --cfg.model "node" \
    --cfg.experiment_number=3 \
    --cfg.seed=123 &

wait

julia --startup-file=no --threads=16 --project=. \
    converter.jl \
    --cfg.model "snode" \
    --cfg.experiment_number=1 \
    --cfg.seed=12345 &

julia --startup-file=no --threads=16 --project=. \
    converter.jl \
    --cfg.model "mnode" \
    --cfg.experiment_number=2 \
    --cfg.seed=12345 &

julia --startup-file=no --threads=16 --project=. \
    converter.jl \
    --cfg.model "node" \
    --cfg.experiment_number=3 \
    --cfg.seed=12345 &

wait
