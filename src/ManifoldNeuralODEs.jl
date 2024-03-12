module ManifoldNeuralODEs

import PrecompileTools: @recompile_invalidations

@recompile_invalidations begin
    import ADTypes: AutoFiniteDiff, AutoForwardDiff, AutoZygote # , AutoPolyesterForwardDiff
    # import ArrayInterface: parameterless_type, can_setindex, aos_to_soa
    import BatchedRoutines: BatchedRoutines, UniformBlockDiagonalMatrix, batched_gradient,
                            batched_jacobian, batched_mul, batched_pinv
    # import BlockDiagonals: BlockDiagonal
    # import CommonSolve: solve!, solve, init
    using ConcreteStructs: @concrete
    using ChainRulesCore: ChainRulesCore
    # import ChainRulesCore: HasReverseMode, NoTangent, RuleConfig, rrule, rrule_via_ad,
    #                        ProjectTo
    # import DiffEqBase: _concrete_solve_adjoint, _get_tolerance, DiffEqBase
    # import DiffEqCallbacks: DiscreteCallback
    using FastClosures: @closure
    using ForwardDiff: ForwardDiff
    # import Functors: fmap
    # import LinearAlgebra: Symmetric, pinv, cholesky!, lu!, issuccess, ldiv!, axpy!
    # import LinearSolve
    using Lux: Lux, AbstractExplicitContainerLayer, _eachslice, StatefulLuxLayer
    # import NNlib: batched_transpose, batched_mul
    # import NonlinearSolve: GaussNewton, TrustRegion, LevenbergMarquardt, NewtonRaphson
    # import PolyesterForwardDiff
    # import ReverseDiff
    using SciMLBase: SciMLBase, NonlinearFunction, NonlinearProblem, ODEFunction,
                     ODEProblem, ReturnCode, isinplace, solve
    # import SciMLBase: AbstractAdjointSensitivityAlgorithm,
    #                   NonlinearLeastSquaresProblem,
    #                   UJacobianWrapper, isinplace, successful_retcode,
    #                   terminate!, u_modified!, reinit!, remake, TrackerOriginator,
    #                   ReverseDiffOriginator, ChainRulesOriginator, ADOriginator, SciMLBase,
    #                   ReturnCode
    # import SciMLSensitivity
    # import SimpleNonlinearSolve: AbstractSimpleNonlinearSolveAlgorithm, SimpleGaussNewton,
    #                              SimpleNewtonRaphson, SimpleNonlinearSolve
    # import Zygote
end

const CRC = ChainRulesCore

abstract type AbstractManifoldNeuralODE <: AbstractExplicitContainerLayer{(:model,)} end

@inline _unwrap_batched_array(x::AbstractArray) = x
@inline _unwrap_batched_array(x::UniformBlockDiagonalMatrix) = x.data

@inline _wrap_batched_array(x::AbstractArray{T, 3}) where {T} = UniformBlockDiagonalMatrix(x)
@inline _wrap_batched_array(x::UniformBlockDiagonalMatrix) = x

# TODO (upstream-patch): ReverseDiff doesn;t work with cat(...; dims=Val(...))
# Fix https://github.com/JuliaDiff/ReverseDiff.jl/blob/c982cde5494fc166965a9d04691f390d9e3073fd/src/derivatives/arrays.jl#L105
function Base.in(x::Int, ::Val{iter}) where {iter}
    iter isa Int && return x == iter
    return x in iter
end

include("neuralode.jl")
include("relaxation.jl")
include("hamiltonian.jl")
# include("projection.jl")
include("utils.jl")
# include("parameter_handling.jl")
# include("simple_newton_projector.jl")
# include("adjoint.jl")
# include("implicit_function.jl")

export NeuralODE
export StabilizedODEFunction, StabilizedNeuralODE
export HamiltonianNN, NeuralHamiltonianODE
# export BatchedManifoldProjection, ManifoldProjectedNeuralODE
# export ImplicitForwardSensitivity, ImplicitFunctionAdjoint
# export SimpleNewtonRaphsonProjector

end
