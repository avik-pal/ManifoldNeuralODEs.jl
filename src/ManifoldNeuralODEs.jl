module ManifoldNeuralODEs

using Reexport: @reexport

using ArrayInterface, ADTypes, ConcreteStructs, FastClosures, Functors, Random
@reexport using Lux, LuxLib
using ChainRulesCore, Tracker, Zygote
@reexport using OrdinaryDiffEq, SciMLSensitivity
using LinearSolve, LinearAlgebra, DiffEqCallbacks, SciMLBase

using SimpleNonlinearSolve: AbstractSimpleNonlinearSolveAlgorithm, ImmutableNonlinearProblem

const CRC = ChainRulesCore

include("utils.jl")

# Lux-level wrappers for baselines and our algorithm
include("neural_odes.jl")

# Core Implementation of our Algorithm
include("projection.jl")
include("nonlinear_solve.jl")

export ones_like, zeros_like, fill_like
export stateless_apply_with_zygote_grad
export BatchedOps

export NeuralODE, StabilizedNeuralODE

export SingleFactorizeBatchedNewtonRaphson, BatchedNewtonRaphson

export SimpleManifoldProjection, ManifoldProjection

end
