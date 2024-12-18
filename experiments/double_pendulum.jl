using ManifoldNeuralODEs,
    OrdinaryDiffEq,
    LinearAlgebra,
    Random,
    StableRNGs,
    Boltz,
    ComponentArrays,
    ArrayInterface
using Optimization,
    OptimizationOptimJL, OptimizationOptimisers, LineSearches, ParameterSchedulers
using OnlineStats, Printf, Statistics, ProgressTables, Setfield
using JLD2

using Comonicon: @main

@isdefined(includet) ? includet("plotting.jl") : include("plotting.jl")
@isdefined(includet) ? includet("common.jl") : include("common.jl")

function initial_conditions(rng::AbstractRNG, ::Type{T}, N::Int) where {T}
    ϕ = T(π / 4) .+ T(π / 2) .* rand(rng, T, N)
    return stack((ϕ, ϕ, zeros(T, N), zeros(T, N)); dims=1)
end

function double_pendulum_problem(u, p, _)
    θ₁, θ₂, ω₁, ω₂ = eachrow(u)
    m₁, m₂, l₁, l₂, g = 1.0f0, 1.0f0, 1.0f0, 1.0f0, 9.81f0
    dω₁ =
        (
            -g .* (2 .* m₁ .+ m₂) .* sin.(θ₁) .- m₂ .* g .* sin.(θ₁ .- 2 .* θ₂) .-
            2 .* sin.(θ₁ .- θ₂) .* m₂ .* (ω₂ .^ 2 .* l₂ .+ ω₁ .^ 2 .* l₁ .* cos.(θ₁ .- θ₂))
        ) ./ (l₁ .* (2 .* m₁ .+ m₂ .- m₂ .* cos.(2 .* (θ₁ .- θ₂))))
    dω₂ =
        (
            2 .* sin.(θ₁ .- θ₂) .* (
                ω₁ .^ 2 .* l₁ .* (m₁ .+ m₂) .+ g .* (m₁ .+ m₂) .* cos.(θ₁) .+
                ω₂ .^ 2 .* l₂ .* m₂ .* cos.(θ₁ .- θ₂)
            )
        ) ./ (l₂ .* (2 .* m₁ .+ m₂ .- m₂ .* cos.(2 .* (θ₁ .- θ₂))))
    return stack((ω₁, ω₂, dω₁, dω₂); dims=1)
end

function constraints(u::AbstractMatrix{T}, _) where {T}
    θ₁, θ₂, ω₁, ω₂ = eachrow(u)
    m₁, m₂, l₁, l₂, g = 1.0f0, 1.0f0, 1.0f0, 1.0f0, 9.81f0
    return reshape(
        (
            T(0.5) .* m₁ .* l₁ .^ 2 .* ω₁ .^ 2 .+
            T(0.5) .* m₂ .* (
                l₁ .^ 2 .* ω₁ .^ 2 +
                l₂ .^ 2 .* ω₂ .^ 2 +
                2l₁ .* l₂ .* ω₁ .* ω₂ .* cos.(θ₁ .- θ₂)
            )  # Kinetic energy
        ) + (
            -(m₁ + m₂) .* g .* l₁ .* cos.(θ₁) .- m₂ .* g .* l₂ .* cos.(θ₂)  # Potential energy
        ),
        1,
        :,
    )
end

function constraints_jacobian(u::AbstractMatrix{T}, _) where {T}
    θ₁, θ₂, ω₁, ω₂ = eachrow(u)
    m₁, m₂, l₁, l₂, g = 1.0f0, 1.0f0, 1.0f0, 1.0f0, 9.81f0
    return ArrayInterface.aos_to_soa(
        reshape(
            stack(
                (
                    -m₂ .* l₁ .* l₂ .* ω₁ .* ω₂ .* sin.(θ₁ .- θ₂) .+
                    (m₁ .+ m₂) .* g .* l₁ .* sin.(θ₁),
                    m₂ .* l₁ .* l₂ .* ω₁ .* ω₂ .* sin.(θ₁ .- θ₂) .+
                    m₂ .* g .* l₂ .* sin.(θ₂),
                    m₁ .* l₁ .^ 2 .* ω₁ .+ m₂ .* l₁ .^ 2 .* ω₁ .+
                    m₂ .* l₁ .* l₂ .* ω₂ .* cos.(θ₁ .- θ₂),
                    m₂ .* l₂ .^ 2 .* ω₂ .+ m₂ .* l₁ .* l₂ .* ω₁ .* cos.(θ₁ .- θ₂),
                );
                dims=1,
            ),
            1,
            4,
            :,
        ),
    )
end

function generate_training_data_double_pendulum(;
    N::Int=64,
    T::Type{<:AbstractFloat}=Float64,
)
    return generate_training_data(
        "double_pendulum";
        N,
        T,
        constraints,
        ode_fn=double_pendulum_problem,
        initial_conditions,
        get_training_tspan=Returns((0.0f0, 5.0f0)),
        constraints_jacobian,
        long_tspan=(0.0f0, 250.0f0),
        err_tol=1e-6,
    )
end
