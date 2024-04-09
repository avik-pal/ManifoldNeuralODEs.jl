module ManifoldNeuralODEsExperiments

using BatchedRoutines: BatchedRoutines, UniformBlockDiagonalOperator
using ConcreteStructs: @concrete
using FastClosures: @closure
using MLUtils: fill_like, zeros_like
using Random: AbstractRNG
using StableRNGs: StableRNG

using Lux: Lux, StatefulLuxLayer
using ManifoldNeuralODEs: ManifoldNeuralODEs, multiple_shooting
using ComponentArrays: ComponentArray

using Optimization: Optimization, OptimizationFunction, OptimizationProblem
using OptimizationOptimisers: Optimisers
using OptimizationOptimJL: Optim
using Zygote: Zygote

using Dates: now
using LinearAlgebra: LinearAlgebra
using Printf: @printf
using Statistics: mean, median, var

using CairoMakie: CairoMakie, Figure, Axis, @L_str

abstract type AbstractDynamicalSystem{T} <: Function end

@inline Base.eltype(::AbstractDynamicalSystem{T}) where {T} = T

@inline function constraints(dyn::AbstractDynamicalSystem)
    return @closure (u, t) -> constraints(dyn, u, t)
end

@inline function nn_input(dyn::AbstractDynamicalSystem)
    return @closure (u, t) -> nn_input(dyn, u, t)
end

@inline nn_input(::AbstractDynamicalSystem, u::AbstractMatrix, t) = u

# Dynamical Systems
@concrete struct ProblemSetup{T <: AbstractDynamicalSystem}
    system::T
    rng
    u0
    p
    tspan
    Δt
    tspan_target
end

@inline function ProblemSetup(::Type{DS}, seed::Int, ::Type{T},
        N::Union{Int, Nothing}) where {DS, T <: AbstractFloat}
    return ProblemSetup(DS, StableRNG(seed), T, N)
end

include("systems/converter.jl")
include("systems/double_pendulum.jl")
include("systems/keplar_system.jl")
include("systems/rigid_body.jl")
include("systems/robot_arm.jl")
include("systems/two_body_problem.jl")

include("train.jl")

include("plotting.jl")

export ProblemSetup, nn_input
export RobotArm

export train_model

export plot_trajectory

end