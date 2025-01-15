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

function initial_conditions(rng::AbstractRNG, ::Type{T}, N::Int) where {T}
    return rand(rng, T, 2, N) .* T(1.5) .+ T(0.5)
end

function lotka_volterra(u, p, t)
    x, y = eachrow(u)
    dx = x .- x .* y
    dy = -y .+ x .* y
    return stack((dx, dy); dims=1)
end

safe_log(x) = x > 0 ? log(x) : eltype(x)(-100) # prevent NaNs in log
∇safe_log(x) = x > 0 ? 1 / x : eltype(x)(0)

∇log(x) = inv(x)

function constraints(u::AbstractMatrix{T}, _) where {T}
    x, y = eachrow(u)
    return reshape(x .- log.(x) .+ y .- log.(y), 1, :)
end

function constraints_jacobian(u::AbstractMatrix{T}, _) where {T}
    x, y = eachrow(u)
    x = reshape(x, 1, 1, :)
    y = reshape(y, 1, 1, :)
    return ArrayInterface.aos_to_soa(hcat(1 .- ∇log.(x), 1 .- ∇log.(y)))
end

function generate_training_data_lv(; N::Int=64, T::Type{<:AbstractFloat}=Float64)
    return generate_training_data(
        "lotka_volterra";
        N,
        T,
        constraints,
        ode_fn=lotka_volterra,
        initial_conditions,
        get_training_tspan=u0 -> begin
            x, y = eachrow(u0)
            H = x .- NaNMath.log.(x) .- 1 .+ y .- NaNMath.log.(y) .- 1
            period = maximum(@. 2π * (1 + H ./ 6 .+ H .^ 2 ./ 144)) + 0.1f0
            return (0.0f0, eltype(u0)(period))
        end,
        constraints_jacobian,
        long_tspan=(0.0f0, 250.0f0),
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
    wandb_run_name = "LV_seed-$(seed)_kind-$(kind)_minibatch-$(minibatch_epochs)_\
                      fullbatch-$(fullbatch_maxiters)_nhid-$(nhidden)_hdim-$(hidden_dims)"
    if occursin("stabilized", kind)
        wandb_run_name *= "_gamma-$(gamma)"
    end

    base_model = Chain(
        Dense(2 => hidden_dims, tanh),
        [Dense(hidden_dims => hidden_dims, tanh) for _ = 1:(nhidden-1)]...,
        Dense(hidden_dims => 2),
    )

    constraints_in_loss = startswith(string(kind), "soft_constraints")
    kind = constraints_in_loss ? Symbol(string(kind)[18:end]) : kind

    (target_points, target_tsteps, target_points_gt, target_tsteps_gt) =
        generate_training_data_lv()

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
            projection_kwargs=(; abstol=1e-4, single_factorize=true),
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
        expt_dir=joinpath(@__DIR__, "..", "results", "lotka_volterra"),
        constraints=constraints,
        gamma,
        wandb_run_name,
        pretrain_node,
    )
end
