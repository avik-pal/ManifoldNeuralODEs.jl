module ManifoldNeuralODEs

import PrecompileTools: @recompile_invalidations

@recompile_invalidations begin
    using ArrayInterface: ArrayInterface
    import ADTypes: AutoFiniteDiff, AutoForwardDiff, AutoZygote
    import BatchedRoutines: BatchedRoutines, UniformBlockDiagonalOperator, batched_gradient,
                            batched_jacobian, batched_mul, batched_pinv, nbatches,
                            batched_transpose
    using ComponentArrays: ComponentArray, ComponentArrays
    using ConcreteStructs: @concrete
    using ChainRulesCore: ChainRulesCore, NoTangent
    using DiffEqBase: DiffEqBase
    using FastClosures: @closure
    using ForwardDiff: ForwardDiff
    using LinearAlgebra: LinearAlgebra, axpy!, cholesky!, ldiv!
    using Lux: Lux, CompactLuxLayer, StatefulLuxLayer, @compact
    using LuxCore: LuxCore, AbstractExplicitLayer, AbstractExplicitContainerLayer
    using OhMyThreads: OhMyThreads, tmap, tmapreduce, @tasks
    using Polyester: @batch
    using ReverseDiff: ReverseDiff
    using SciMLBase: SciMLBase, AbstractAdjointSensitivityAlgorithm, DiscreteCallback,
                     NonlinearFunction, NonlinearProblem, ODEFunction, ODEProblem,
                     ReturnCode, isinplace, solve
    using SciMLSensitivity: SciMLSensitivity, BacksolveAdjoint, GaussAdjoint,
                            InterpolatingAdjoint, QuadratureAdjoint, ZygoteVJP
    using SimpleNonlinearSolve: SimpleNonlinearSolve, AbstractSimpleNonlinearSolveAlgorithm
    using Statistics: mean
    using Setfield: @set, @set!
    using Tracker: Tracker
    using Zygote: Zygote  # Keep this for testing. Remove it before release
end

const CRC = ChainRulesCore

@inline _unwrap_batched_array(x::AbstractArray) = x
@inline _unwrap_batched_array(x::UniformBlockDiagonalOperator) = x.data

@inline _wrap_batched_array(x::AbstractArray{T, 3}) where {T} = UniformBlockDiagonalOperator(x)
@inline _wrap_batched_array(x::UniformBlockDiagonalOperator) = x

# TODO (upstream-patch): ReverseDiff doesn't work with cat(...; dims=Val(...))
# Fix https://github.com/JuliaDiff/ReverseDiff.jl/blob/c982cde5494fc166965a9d04691f390d9e3073fd/src/derivatives/arrays.jl#L105
function Base.in(x::Int, ::Val{iter}) where {iter}
    iter isa Int && return x == iter
    return x in iter
end

# TODO (upstream-patch): Chain Rules doesn't have an rrule for stack
function CRC.rrule(::typeof(stack), xs::Tuple; dims=length(axes(last(xs))))
    y = stack(xs; dims)
    proj = CRC.ProjectTo(xs)
    ∇stack(Δ) = NoTangent(), proj(eachslice(Δ; dims=dims))
    return y, ∇stack
end

# TODO (upstream-patch): Tracker
function Base.sum(f::F, xs::Tracker.TrackedArray; dims=:) where {F}
    return sum(f.(xs); dims)
end

# FIXME: This is not the correct way to do this
# function BatchedRoutines.batched_mul(
#         A::Tracker.TrackedArray{T1, 3}, B::Tracker.TrackedArray{T2, 3}) where {T1, T2}
#     return mapfoldl((x, y) -> cat(x, y; dims=Val(3)),
#         zip(BatchedRoutines.batchview(A), BatchedRoutines.batchview(B))) do (Aᵢ, Bᵢ)
#             @show typeof(copy(Aᵢ)), typeof(copy(Bᵢ))
#         return copy(Aᵢ) * copy(Bᵢ)
#     end
# end

# Time Propagation
struct ArrayAndTime{A <: AbstractArray, T <: Real}
    array::A
    time::T
end

function LuxCore.apply(layer::AbstractExplicitLayer, x::ArrayAndTime, ps, st)
    y, st_ = layer(x.array, ps, st)
    return ArrayAndTime(y, x.time), st_
end

include("neuralode.jl")
include("ode_functions.jl")
include("projection_algs.jl")
include("utils.jl")
include("multiple_shooting.jl")

export NeuralODE
export StabilizedODEFunction, StabilizedNeuralODE
export HamiltonianNN, NeuralHamiltonianODE
export SingleFactorizeManifoldProjection, SimpleManifoldProjection, RobustManifoldProjection
export ManifoldProjectedNeuralODE

end
