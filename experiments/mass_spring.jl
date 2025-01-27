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
    x0 = rand(rng, T, N) .- T(0.5)
    v0 = rand(rng, T, N) .- T(0.5)
    return stack((x0, v0); dims=1)
end

function mass_spring(u, p, t)
    x, v = eachrow(u)
    return stack((v, -x); dims=1)
end

function constraints(u::AbstractMatrix{T}, _) where {T}
    x, v = eachrow(u)
    return reshape(T(0.5) .* (x .^ 2 .+ v .^ 2), 1, :)
end

function constraints_jacobian(u::AbstractMatrix{T}, _) where {T}
    return ArrayInterface.aos_to_soa(reshape(u, 1, 2, :))
end

function generate_training_data_mass_spring(; N::Int=64, T::Type{<:AbstractFloat}=Float64)
    return generate_training_data(
        "mass_spring";
        N,
        T,
        constraints,
        ode_fn=mass_spring,
        initial_conditions,
        get_training_tspan=u0 -> (0.0f0, eltype(u0)(10.0)),
        constraints_jacobian,
        long_tspan=(0.0f0, 500.0f0),
        err_tol=1e-6,
    )
end

@main function main(
    kind::String="projected";
    seed::Int=1234,
    minibatch_epochs::Int=30,
    fullbatch_maxiters::Int=100,
    # Model options
    nhidden::Int=3,
    hidden_dims::Int=16,
    solver=Tsit5(),
    gamma=0.05f0,
    ode_solver_options=(; abstol=1e-5, reltol=1e-3, save_everystep=false, verbose=false),
)
    wandb_run_name = "MS_seed-$(seed)_kind-$(kind)_minibatch-$(minibatch_epochs)_\
                      fullbatch-$(fullbatch_maxiters)_nhid-$(nhidden)_hdim-$(hidden_dims)"
    if occursin("stabilized", kind)
        wandb_run_name *= "_gamma-$(gamma)"
    end

    base_model = Chain(
        Dense(2 => hidden_dims, gelu),
        [Dense(hidden_dims => hidden_dims, gelu) for _ in 1:(nhidden - 1)]...,
        Dense(hidden_dims => 1),
    )
    second_order_model = SecondOrderDynamics(base_model)

    constraints_in_loss = startswith(string(kind), "soft_constraints")
    kind = constraints_in_loss ? Symbol(string(kind)[18:end]) : kind

    (target_points, target_tsteps, target_points_gt, target_tsteps_gt) = generate_training_data_mass_spring()

    if kind == "vanilla"
        node = NeuralODE(
            second_order_model, extrema(target_tsteps), solver; ode_solver_options...
        )
    elseif kind == "projected"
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
        expt_dir=joinpath(@__DIR__, "..", "results", "mass_spring"),
        constraints=constraints,
        gamma,
        wandb_run_name,
    )
end
