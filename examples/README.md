# Running the Experiments

## Two-Body Problem

```bash
julia --startup-file=no --threads=auto --project=ManifoldNeuralODEs.jl/examples \
    ManifoldNeuralODEs.jl/examples/two_body_problem.jl \
    --cfg.model <"node"/"mnode"/"snode"/"hnode"> \
    --cfg.augment_dim 0 \
    --cfg.seed 0
```

## Robot Arm

## Double Pendulum

## DC to DC Converter

## Rigid Body
