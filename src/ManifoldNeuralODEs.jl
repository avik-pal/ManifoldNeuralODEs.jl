module ManifoldNeuralODEs

import PrecompileTools: @recompile_invalidations

@recompile_invalidations begin
    import ADTypes: AutoForwardDiff
    import ArrayInterface: parameterless_type
    import BlockDiagonals: BlockDiagonal
    import CommonSolve: solve!, solve, init
    import ConcreteStructs: @concrete
    import ChainRulesCore: HasReverseMode, NoTangent, RuleConfig, rrule, rrule_via_ad
    import DiffEqCallbacks: DiscreteCallback
    import FastClosures: @closure
    import ForwardDiff
    import LinearAlgebra: pinv
    import Lux: AbstractExplicitContainerLayer, _eachslice
    import Lux.Experimental: StatefulLuxLayer
    import NNlib: batched_transpose, batched_mul
    import NonlinearSolve: SimpleGaussNewton, SimpleNewtonRaphson
    import SciMLBase: NonlinearFunction, NonlinearLeastSquaresProblem, NonlinearProblem,
                      ODEFunction, ODEProblem, UJacobianWrapper, isinplace,
                      successful_retcode, terminate!, u_modified!, reinit!
end

abstract type AbstractManifoldNeuralODE <: AbstractExplicitContainerLayer{(:model,)} end

include("neuralode.jl")
include("relaxation.jl")
include("projection.jl")
include("jacobian.jl")
include("utils.jl")

export NeuralODE
export StabilizedODEFunction, StabilizedNeuralODE
export BatchedManifoldProjection, ManifoldProjectedNeuralODE

end
