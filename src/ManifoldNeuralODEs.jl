module ManifoldNeuralODEs

import PrecompileTools: @recompile_invalidations

@recompile_invalidations begin
    using ArrayInterface, ChainRulesCore, ConcreteStructs, DiffEqCallbacks, FastClosures,
          ForwardDiff, LinearAlgebra, Lux, SciMLBase

    using Zygote

    import ChainRulesCore as CRC
    import Lux.Experimental: @compact, StatefulLuxLayer
end

abstract type AbstractManifoldNeuralODE <: Lux.AbstractExplicitContainerLayer{(:model,)} end

include("stabilized.jl")
include("projection.jl")
include("utils.jl")

export StabilizedODEFunction, StabilizedNeuralODE

end
