# ManifoldNeuralODEs

[![Build Status](https://github.com/LuxDL/ManifoldNeuralODEs.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/LuxDL/ManifoldNeuralODEs.jl/actions/workflows/CI.yml?query=branch%3Amain)
[![Coverage](https://codecov.io/gh/LuxDL/ManifoldNeuralODEs.jl/branch/main/graph/badge.svg)](https://codecov.io/gh/LuxDL/ManifoldNeuralODEs.jl)
[![Aqua](https://raw.githubusercontent.com/JuliaTesting/Aqua.jl/master/badge.svg)](https://github.com/JuliaTesting/Aqua.jl)

> [!WARNING]
> This is a research repository and will not be registry. Models here will be made available
> through Boltz.jl

Solve Neural ODEs on arbitrary manifolds in Julia. Implemented Techniques include:

1. [Stabilized Neural ODEs](https://openreview.net/forum?id=zO2dAQfvH): This effectively
   does a continuous Relaxation of the ODE dynamics. This is very simple to work with but
   incurs heavy runtime costs.
