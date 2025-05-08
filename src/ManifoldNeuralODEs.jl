module ManifoldNeuralODEs

using Reexport: @reexport

using ArrayInterface, ADTypes, ConcreteStructs, FastClosures, Functors, Random
@reexport using Lux, LuxLib, NNlib
using ChainRulesCore, Tracker, Zygote
@reexport using OrdinaryDiffEqTsit5,
    OrdinaryDiffEqRosenbrock, OrdinaryDiffEqNonlinearSolve, SciMLSensitivity
using LinearSolve, LinearAlgebra, DiffEqCallbacks, SciMLBase
using Setfield

using SimpleNonlinearSolve: AbstractSimpleNonlinearSolveAlgorithm, ImmutableNonlinearProblem

const CRC = ChainRulesCore

include("utils.jl")

# Lux-level wrappers for baselines and our algorithm
include("neural_odes.jl")
include("models.jl")

# Core Implementation of our Algorithm
include("projection.jl")
include("nonlinear_solve.jl")

include("multiple_shooting.jl")

include("stochastic_lbfgs.jl")

# !!!Hack warning!!!
const LuxLibTrackerExt = Base.get_extension(LuxLib, :LuxLibTrackerExt)

function LuxLibTrackerExt.tracker_data(
    t::Tracker.TrackedArray{
        <:Any,
        <:Any,
        <:Union{
            <:SciMLBase.NonlinearSolution,
            Base.ReshapedArray{<:Any,<:Any,<:SciMLBase.NonlinearSolution},
        },
    },
)
    u = Tracker.data(t)
    u isa SciMLBase.NonlinearSolution && return u.u
    return reshape(ancestor(u).u, size(u))
end

function CRC.rrule(::Type{NNlib.BatchedAdjoint}, x::AbstractArray{T,3}) where {T}
    ∇BatchedAdjoint(Δx) = NoTangent(), parent(CRC.unthunk(Δx))
    return NNlib.BatchedAdjoint(x), ∇BatchedAdjoint
end

export ones_like, zeros_like, fill_like
export stateless_apply_with_zygote_grad
export BatchedOps
export NeuralODESolution
export multiple_shooting

export NeuralODE, StabilizedNeuralODE, ManifoldProjectedNeuralODE, MassMatrixNeuralODE
export ArbitraryTimeNeuralODE
export SecondOrderDynamics

export SingleFactorizeBatchedNewtonRaphson, BatchedNewtonRaphson

export SimpleManifoldProjection, ManifoldProjection

export StochasticLBFGS

end
