module ManifoldNeuralODEs

using ADTypes, ConcreteStructs, FastClosures, Functors, Random
using Lux, LuxLib
using ChainRulesCore, Tracker, Zygote
using OrdinaryDiffEq, SciMLSensitivity

const CRC = ChainRulesCore

include("utils.jl")

include("neural_odes.jl")

export ones_like, zeros_like, fill_like
export stateless_apply_with_zygote_grad

end
