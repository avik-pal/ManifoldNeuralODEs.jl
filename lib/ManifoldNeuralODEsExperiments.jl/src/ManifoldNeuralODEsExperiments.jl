module ManifoldNeuralODEsExperiments

using Adapt: Adapt
using BatchedRoutines: BatchedRoutines, UniformBlockDiagonalOperator
using ConcreteStructs: @concrete
using Configurations: @option
using FastClosures: @closure
using Functors: Functors
using IterTools: IterTools, ncycle
using JLD2: JLD2
using MLUtils: fill_like, zeros_like
using Random: AbstractRNG, Xoshiro
using StableRNGs: StableRNG

using Lux: Lux, StatefulLuxLayer, ToSimpleChainsAdaptor, Chain, Dense
using SimpleChains: static
using ManifoldNeuralODEs: ManifoldNeuralODEs, multiple_shooting
using ComponentArrays: ComponentArray

using LineSearches: LineSearches
using Optimization: Optimization, OptimizationFunction, OptimizationProblem
using OptimizationOptimisers: Optimisers
using OptimizationOptimJL: Optim
using ParameterSchedulers: ParameterSchedulers
using Zygote: Zygote

using Dates: now
using GarishPrint: pprint
using LinearAlgebra: LinearAlgebra
using Printf: @printf, @sprintf
using Statistics: mean, median, var

using DataFrames: DataFrame
using CSV: CSV

using CairoMakie: CairoMakie, Figure, Axis, save, @L_str

using ThreadPinning: ThreadPinning

abstract type AbstractDynamicalSystem{T} <: Function end

@inline Base.eltype(::AbstractDynamicalSystem{T}) where {T} = T

for fn in (:constraints, :constraints_jacobian, :nn_input)
    @eval begin
        @inline $(fn)(dyn::AbstractDynamicalSystem) = @closure (u, t) -> $(fn)(dyn, u, t)
    end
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
    u0_test
end

@inline function ProblemSetup(::Type{DS}, seed::Int, ::Type{T},
        N::Union{Int, Nothing}) where {DS, T <: AbstractFloat}
    return ProblemSetup(DS, StableRNG(seed), T, N)
end

include("options.jl")

include("systems/converter.jl")
include("systems/double_pendulum.jl")
include("systems/keplar_system.jl")
include("systems/rigid_body.jl")
include("systems/robot_arm.jl")
include("systems/two_body_problem.jl")

include("train.jl")

include("plotting.jl")

export ProblemSetup, RobotArm, DCDCConverter, TwoBodyProblem
export train_model
export plot_trajectory

end