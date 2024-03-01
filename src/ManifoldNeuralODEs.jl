module ManifoldNeuralODEs

import PrecompileTools: @recompile_invalidations

@recompile_invalidations begin
    import ADTypes: AutoForwardDiff, AutoZygote
    import ArrayInterface: parameterless_type
    import BlockDiagonals: BlockDiagonal
    import CommonSolve: solve!, solve, init
    import ConcreteStructs: @concrete
    import ChainRulesCore: HasReverseMode, NoTangent, RuleConfig, rrule, rrule_via_ad,
                           ProjectTo
    import DiffEqBase: _concrete_solve_adjoint
    import DiffEqCallbacks: DiscreteCallback
    import FastClosures: @closure
    import ForwardDiff
    import Functors: fmap
    import LinearAlgebra: pinv, lu!, issuccess
    import LinearSolve
    import Lux: AbstractExplicitContainerLayer, _eachslice, StatefulLuxLayer
    import NNlib: batched_transpose, batched_mul
    import NonlinearSolve: SimpleGaussNewton, SimpleNewtonRaphson, GaussNewton, TrustRegion,
                           LevenbergMarquardt, NewtonRaphson
    import ReverseDiff
    import SciMLBase: AbstractAdjointSensitivityAlgorithm, NonlinearFunction,
                      NonlinearLeastSquaresProblem, NonlinearProblem, ODEFunction,
                      ODEProblem, UJacobianWrapper, isinplace, successful_retcode,
                      terminate!, u_modified!, reinit!, remake, TrackerOriginator,
                      ReverseDiffOriginator, ChainRulesOriginator, ADOriginator, SciMLBase
    import SciMLSensitivity
    import Zygote
end

abstract type AbstractManifoldNeuralODE <: AbstractExplicitContainerLayer{(:model,)} end

include("neuralode.jl")
include("relaxation.jl")
include("projection.jl")
include("jacobian.jl")
include("utils.jl")
include("parameter_handling.jl")
include("adjoint.jl")
include("implicit_function.jl")

export NeuralODE
export StabilizedODEFunction, StabilizedNeuralODE
export BatchedManifoldProjection, ManifoldProjectedNeuralODE
export NLLSForwardSensitivity, ImplicitFunctionAdjoint

end
