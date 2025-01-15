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
    T::Type{<:AbstractFloat}=BigFloat,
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
        long_tspan=(0.0f0, 100.0f0),
        err_tol=1e-6,
        solver_traindata=Vern9(),
        solver_full=Vern9(),
    )
end

@main function main(
    kind::String="projected";
    seed::Int=1234,
    minibatch_epochs::Int=400,
    fullbatch_maxiters::Int=250,
    # Model options
    nhidden::Int=3,
    hidden_dims::Int=64,
    solver=Tsit5(),
    gamma=0.05f0,
    ode_solver_options=(; abstol=1e-5, reltol=1e-3, save_everystep=false, verbose=false),
)
    wandb_run_name = "DBLPEN_seed-$(seed)_kind-$(kind)_minibatch-$(minibatch_epochs)_\
                      fullbatch-$(fullbatch_maxiters)_nhid-$(nhidden)_hdim-$(hidden_dims)"
    if occursin("stabilized", kind)
        wandb_run_name *= "_gamma-$(gamma)"
    end

    base_model = Chain(
        Dense(6 => hidden_dims, tanh; init_bias=zeros32),
        [
            Dense(hidden_dims => hidden_dims, tanh; init_bias=zeros32) for _ = 1:(nhidden-1)
        ]...,
        Dense(hidden_dims => 2; init_bias=zeros32),
    )

    second_order_model = @compact(; base_model) do u::AbstractMatrix
        θ₁, θ₂, ω₁, ω₂ = eachrow(u)
        θ₁ = reshape(θ₁, 1, size(θ₁)...)
        θ₂ = reshape(θ₂, 1, size(θ₂)...)
        ω₁ = reshape(ω₁, 1, size(ω₁)...)
        ω₂ = reshape(ω₂, 1, size(ω₂)...)
        sθ₁ = sin.(θ₁)
        cθ₁ = cos.(θ₁)
        sθ₂ = sin.(θ₂)
        cθ₂ = cos.(θ₂)
        @return vcat(ω₁, ω₂, base_model(vcat(ω₁, ω₂, sθ₁, cθ₁, sθ₂, cθ₂)))
    end

    constraints_in_loss = startswith(string(kind), "soft_constraints")
    kind = constraints_in_loss ? Symbol(string(kind)[18:end]) : kind

    (target_points, target_tsteps, target_points_gt, target_tsteps_gt) =
        generate_training_data_double_pendulum()

    node =
        NeuralODE(second_order_model, extrema(target_tsteps), solver; ode_solver_options...)
    if kind == "vanilla"
        node = node
        pretrain_node = nothing
    elseif kind == "projected"
        pretrain_node = node
        node = ManifoldProjectedNeuralODE(
            second_order_model,
            constraints,
            extrema(target_tsteps),
            solver;
            manifold_jacobian=constraints_jacobian,
            jacobian_ad=AutoForwardDiff(),
            projection_kwargs=(; abstol=1e-6, single_factorize=true),
            ode_solver_options...,
        )
    elseif kind == "stabilized"
        pretrain_node = node
        node = StabilizedNeuralODE(
            second_order_model,
            constraints,
            gamma,
            extrema(target_tsteps),
            solver;
            manifold_jacobian=constraints_jacobian,
            jacobian_ad=AutoForwardDiff(),
            ode_solver_options...,
        )
    else
        error("Unknown kind of model: $(kind)")
    end

    return train_model(
        Symbol(kind),
        (target_points, target_tsteps, target_points_gt, target_tsteps_gt),
        node;
        seed,
        minibatch_epochs,
        fullbatch_maxiters,
        expt_dir=joinpath(@__DIR__, "..", "results", "double_pendulum"),
        constraints=constraints,
        gamma,
        plot_every=500,
        wandb_run_name,
        pretrain_node,
    )
end
