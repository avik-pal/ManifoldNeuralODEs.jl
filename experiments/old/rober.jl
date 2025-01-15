using ManifoldNeuralODEs,
    OrdinaryDiffEq,
    LinearAlgebra,
    Random,
    StableRNGs,
    Boltz,
    ComponentArrays,
    ArrayInterface
using Optimization,
    OptimizationOptimJL, OptimizationOptimisers, LineSearches, ParameterSchedulers, NaNMath
using OnlineStats, Printf, Statistics, ProgressTables, Setfield
using JLD2

using Comonicon: @main

@isdefined(includet) ? includet("plotting.jl") : include("plotting.jl")
@isdefined(includet) ? includet("common.jl") : include("common.jl")

function rober(u, p, t)
    k₁, k₂, k₃ = (0.04, 3e7, 1e4)
    y₁, y₂, y₃ = eachrow(u)
    dy₁ = @. -k₁ * y₁ + k₃ * y₂ * y₃
    dy₂ = @. k₁ * y₁ - k₂ * y₂^2 - k₃ * y₂ * y₃
    dy₃ = @. k₂ * y₂^2
    return stack((dy₁, dy₂, dy₃); dims=1)
end

function constraints(u, _)
    y₁, y₂, y₃ = eachrow(u)
    return reshape(y₁ .+ y₂ .+ y₃ .- 1, 1, :)
end

function constraints_jacobian(u, _)
    return ones(eltype(u), 1, 3, size(u, 2))
end

function initial_conditions(rng::AbstractRNG, ::Type{T}, N::Int) where {T}
    y₁ = rand(rng, T, N)
    y₂ = rand(rng, T, N)
    y₃ = 1 .- y₁ .- y₂
    return stack((y₁, y₂, y₃); dims=1)
end

function generate_training_data_rober(; N::Int=64, T::Type{<:AbstractFloat}=Float64)
    return generate_training_data(
        "robertson";
        N,
        T,
        constraints,
        ode_fn=rober,
        initial_conditions,
        get_training_tspan=u0 -> (1f-5, 10.0f0),
        constraints_jacobian,
        long_tspan=(1f-5, 32.0f0),
        err_tol=1e-6,
    )
end

@main function main(
    kind::String="projected";
    seed::Int=1234,
    minibatch_epochs::Int=100,
    fullbatch_maxiters::Int=250,
    # Model options
    nhidden::Int=3,
    hidden_dims::Int=256,
    solver=Tsit5(),
    gamma=0.05f0,
    ode_solver_options=(; abstol=1e-5, reltol=1e-3, save_everystep=false, verbose=false),
)
    wandb_run_name = "ROBER_seed-$(seed)_kind-$(kind)_minibatch-$(minibatch_epochs)_\
                      fullbatch-$(fullbatch_maxiters)_nhid-$(nhidden)_hdim-$(hidden_dims)"
    if occursin("stabilized", kind)
        wandb_run_name *= "_gamma-$(gamma)"
    end

    base_model = Chain(
        Dense(3 => hidden_dims, tanh),
        [Dense(hidden_dims => hidden_dims, tanh) for _ = 1:(nhidden-1)]...,
        Dense(hidden_dims => 3),
    )

    constraints_in_loss = startswith(string(kind), "soft_constraints")
    kind = constraints_in_loss ? Symbol(string(kind)[18:end]) : kind

    (target_points, target_tsteps, target_points_gt, target_tsteps_gt) =
    generate_training_data_rober()

    node = NeuralODE(base_model, extrema(target_tsteps), solver; ode_solver_options...)
    if kind == "vanilla"
        node = node
        pretrain_node = nothing
    elseif kind == "projected"
        pretrain_node = node
        node = ManifoldProjectedNeuralODE(
            base_model,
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
            base_model,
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
        expt_dir=joinpath(@__DIR__, "..", "results", "rober"),
        constraints=constraints,
        gamma,
        wandb_run_name,
        pretrain_node,
    )
end
