module ManifoldNeuralODEs

import PrecompileTools: @recompile_invalidations

@recompile_invalidations begin
    import ADTypes: AutoForwardDiff, AutoZygote, AutoPolyesterForwardDiff
    import ArrayInterface: parameterless_type, can_setindex, aos_to_soa
    import BatchedRoutines: BatchedRoutines, batched_jacobian
    import BlockDiagonals: BlockDiagonal
    import CommonSolve: solve!, solve, init
    import ConcreteStructs: @concrete
    import ChainRulesCore: HasReverseMode, NoTangent, RuleConfig, rrule, rrule_via_ad,
                           ProjectTo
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

abstract type AbstractManifoldNeuralODE <: AbstractExplicitContainerLayer{(:model,)} end

include("neuralode.jl")
include("relaxation.jl")
include("projection.jl")
include("utils.jl")
include("parameter_handling.jl")
include("simple_newton_projector.jl")
include("adjoint.jl")
include("implicit_function.jl")

export NeuralODE
export StabilizedODEFunction, StabilizedNeuralODE
export BatchedManifoldProjection, ManifoldProjectedNeuralODE
export ImplicitForwardSensitivity, ImplicitFunctionAdjoint
export SimpleNewtonRaphsonProjector

end
