#!/bin/bash

#SBATCH --job-name=two_body_problem
#SBATCH --output=slurm_logs/two_body_problem/output-%j.txt
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=20
#SBATCH --time=24:00:00

cd /home/gridsan/apal/research/manifolds/ManifoldNeuralODEs.jl

echo "Running with kind: $1"
echo "Running with seed: $2"

/home/gridsan/apal/software/julia/julia-1.11.1/bin/julia --project=. \
    --color=no \
    --startup-file=no \
    --threads=auto \
    experiments/two_body_problem.jl "$1" --seed "$2"
