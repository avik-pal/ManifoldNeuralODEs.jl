module ManifoldNeuralODEs

import PrecompileTools: @recompile_invalidations

@recompile_invalidations begin
    import ADTypes: AutoForwardDiff, AutoZygote, AutoPolyesterForwardDiff
    import ArrayInterface: parameterless_type, can_setindex, aos_to_soa
    import BlockDiagonals: BlockDiagonal
    import CommonSolve: solve!, solve, init
    import ConcreteStructs: @concrete
    import ChainRulesCore: HasReverseMode, NoTangent, RuleConfig, rrule, rrule_via_ad,
                           ProjectTo
    import ChainRules: OneElement  # FIXME: Patch upstream
    import DiffEqBase: _concrete_solve_adjoint, _get_tolerance, DiffEqBase
    import DiffEqCallbacks: DiscreteCallback
    import FastClosures: @closure
    import ForwardDiff
    import Functors: fmap
    import LinearAlgebra: Symmetric, pinv, cholesky!, lu!, issuccess, ldiv!, axpy!
    import LinearSolve
    import Lux: AbstractExplicitContainerLayer, _eachslice, StatefulLuxLayer
    import NNlib: batched_transpose, batched_mul
    import NonlinearSolve: GaussNewton, TrustRegion, LevenbergMarquardt, NewtonRaphson
    import PolyesterForwardDiff
    import ReverseDiff
    import SciMLBase: AbstractAdjointSensitivityAlgorithm, NonlinearFunction,
                      NonlinearLeastSquaresProblem, NonlinearProblem, ODEFunction,
                      ODEProblem, UJacobianWrapper, isinplace, successful_retcode,
                      terminate!, u_modified!, reinit!, remake, TrackerOriginator,
                      ReverseDiffOriginator, ChainRulesOriginator, ADOriginator, SciMLBase,
                      ReturnCode
    import SciMLSensitivity
    import SimpleNonlinearSolve: AbstractSimpleNonlinearSolveAlgorithm, SimpleGaussNewton,
                                 SimpleNewtonRaphson, SimpleNonlinearSolve
    import Zygote
end

can_setindex(::Type{<:OneElement}) = false  # FIXME: Upstream patch

abstract type AbstractManifoldNeuralODE <: AbstractExplicitContainerLayer{(:model,)} end

include("neuralode.jl")
include("relaxation.jl")
include("projection.jl")
include("jacobian.jl")
include("utils.jl")
include("parameter_handling.jl")
include("simple_newton_projector.jl")
include("adjoint.jl")
include("implicit_function.jl")

# FIXME: Upstream to SimpleNonlinearSolve
# From https://github.com/SciML/DiffEqBase.jl/blob/fa65baa31728096fe1d2580a97e161b94b68ee9c/ext/DiffEqBaseReverseDiffExt.jl#L156
import SimpleNonlinearSolve: __internal_solve_up

function __internal_solve_up(prob::NonlinearProblem,
        sensealg::Union{Nothing, SciMLBase.AbstractSensitivityAlgorithm},
        u0::ReverseDiff.TrackedArray,
        u0_changed, p::ReverseDiff.TrackedArray, p_changed,
        alg::AbstractSimpleNonlinearSolveAlgorithm, args...; kwargs...)
    return ReverseDiff.track(__internal_solve_up, prob, sensealg, u0,
        u0_changed, p, p_changed, alg, args...; kwargs...)
end

function __internal_solve_up(prob::NonlinearProblem,
        sensealg::Union{Nothing, SciMLBase.AbstractSensitivityAlgorithm},
        u0::AbstractArray{<:ReverseDiff.TrackedReal}, u0_changed,
        p::AbstractArray{<:ReverseDiff.TrackedReal}, p_changed,
        alg::AbstractSimpleNonlinearSolveAlgorithm, args...; kwargs...)
    return __internal_solve_up(
        prob, sensealg, aos_to_soa(u0), true, aos_to_soa(p), true, alg, args...; kwargs...)
end

ReverseDiff.@grad function __internal_solve_up(prob::NonlinearProblem,
        sensealg::Union{Nothing, SciMLBase.AbstractSensitivityAlgorithm},
        u0, u0_changed, p, p_changed, alg, args...; kwargs...)
    out, ∇internal = DiffEqBase._solve_adjoint(
        prob, sensealg, ReverseDiff.value(u0), ReverseDiff.value(p),
        SciMLBase.ReverseDiffOriginator(), alg, args...; kwargs...)
    function ∇__internal_solve_up(_args...)
        ∂prob, ∂sensealg, ∂u0, ∂p, ∂originator, ∂args... = ∇internal(_args...)
        return (∂prob, ∂sensealg, ∂u0, NoTangent(), ∂p, NoTangent(), ∂originator, ∂args...)
    end
    return Array(out), ∇__internal_solve_up
end

export NeuralODE
export StabilizedODEFunction, StabilizedNeuralODE
export BatchedManifoldProjection, ManifoldProjectedNeuralODE
export ImplicitForwardSensitivity, ImplicitFunctionAdjoint
export SimpleNewtonRaphsonProjector

end
