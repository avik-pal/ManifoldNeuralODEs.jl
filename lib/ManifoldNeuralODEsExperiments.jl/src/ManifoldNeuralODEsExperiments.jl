module ManifoldNeuralODEExperiments

using BatchedRoutines: BatchedRoutines, UniformBlockDiagonalOperator
using FastClosures: @closure
using MLUtils: fill_like, zeros_like
using Random: AbstractRNG

abstract type AbstractDynamicalSystem{T} <: Function end

@inline Base.eltype(::AbstractDynamicalSystem{T}) where {T} = T

function initial_conditions end

# Dynamical Systems
include("systems/converter.jl")
include("systems/double_pendulum.jl")
include("systems/keplar_system.jl")
include("systems/rigid_body.jl")
include("systems/robot_arm.jl")
include("systems/two_body_problem.jl")

end