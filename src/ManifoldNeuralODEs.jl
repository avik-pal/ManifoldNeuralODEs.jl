module ManifoldNeuralODEs

import PrecompileTools: @recompile_invalidations

@recompile_invalidations begin
    using ConcreteStructs, FastClosures, ForwardDiff, LinearAlgebra, Lux, SciMLBase
end

abstract type AbstractManifoldNeuralODE <: Lux.AbstractExplicitContainerLayer{(:model,)} end

include("stabilized.jl")
include("projection.jl")

export StabilizedODEFunction

end
