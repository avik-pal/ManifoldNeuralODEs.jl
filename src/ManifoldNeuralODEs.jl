module ManifoldNeuralODEs

using Lux

abstract type AbstractManifoldNeuralODE <: Lux.AbstractExplicitContainerLayer{(:model,)} end

end
