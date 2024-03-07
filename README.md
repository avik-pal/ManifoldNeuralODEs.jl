# ManifoldNeuralODEs

[![Build Status](https://github.com/LuxDL/ManifoldNeuralODEs.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/LuxDL/ManifoldNeuralODEs.jl/actions/workflows/CI.yml?query=branch%3Amain)
[![Coverage](https://codecov.io/gh/LuxDL/ManifoldNeuralODEs.jl/branch/main/graph/badge.svg)](https://codecov.io/gh/LuxDL/ManifoldNeuralODEs.jl)
[![Aqua](https://raw.githubusercontent.com/JuliaTesting/Aqua.jl/master/badge.svg)](https://github.com/JuliaTesting/Aqua.jl)

> [!WARNING]
> This is a research repository and will not be registered. Models here will be made
> available through Boltz.jl or DiffEqFlux.jl in the future.

Solve Neural ODEs on arbitrary manifolds in Julia. Implemented Techniques include:

1. [Stabilized Neural ODEs](https://openreview.net/forum?id=zO2dAQfvH): This effectively
   does a continuous Relaxation of the ODE dynamics. This is very simple to work with but
   incurs heavy runtime costs.

Overall Improvements that need to be ported to upstream:

- [ ] ManifoldProjection: Has a Lagrange Multiplier version that is faster than doing NLLS
      at every step.
- [ ] ImplicitFunctionAdjoint: Rewrite the SteadyStateAdjoint to use the ImplicitFunction
      approach. This way several adjoints can just fallback to the same code with different
      options.
- [ ] Batched Jacobians and in general Jacobian Utilities: These can go to BatchedArrays.jl
- [ ] ReverseDiff and Tracker support for SimpleNonlinearSolve
