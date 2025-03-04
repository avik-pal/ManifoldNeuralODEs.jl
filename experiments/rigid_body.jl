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
    ϕ = T(0.5) .* rand(rng, T, 1, N)
    return vcat(cos.(ϕ), zeros(T, 1, N), sin.(ϕ))
end

function rigid_body(u::AbstractMatrix{T}, p, t) where {T}
    I₁, I₂, I₃ = T(1.6), T(1), T(2 / 3)
    y₁, y₂, y₃ = u[1:1, :], u[2:2, :], u[3:3, :]
    return vcat(
        (1 ./ I₃ .- 1 ./ I₂) .* y₃ .* y₂,
        (1 ./ I₁ .- 1 ./ I₃) .* y₁ .* y₃,
        (1 ./ I₂ .- 1 ./ I₁) .* y₂ .* y₁,
    )
end

function constraints(u::AbstractMatrix{T}, _) where {T}
    y₁, y₂, y₃ = u[1:1, :], u[2:2, :], u[3:3, :]
    return T(0.5) .* (y₁ .^ 2 .+ y₂ .^ 2 .+ y₃ .^ 2)
end

function constraints_jacobian(u::AbstractMatrix{T}, _) where {T}
    return reshape(u, 1, 3, :)
end

function generate_training_data_rigid_body(; N::Int=64, T::Type{<:AbstractFloat}=Float64)
    return generate_training_data(
        "rigid_body";
        N,
        T,
        constraints,
        ode_fn=rigid_body,
        initial_conditions,
        get_training_tspan=u0 -> (0.0f0, eltype(u0)(25.0)),
        constraints_jacobian,
        long_tspan=(0.0f0, 1000.0f0),
        err_tol=1e-6,
    )
end

# @main
function main(
    kind::String="projected";
    seed::Int=1234,
    minibatch_epochs::Int=25,
    fullbatch_maxiters::Int=150,
    # Model options
    nhidden::Int=3,
    hidden_dims::Int=32,
    solver=Tsit5(),
    gamma=0.05f0,
    ode_solver_options=(; abstol=1e-3, reltol=1e-3, save_everystep=false, verbose=false),
    only_model::Bool=false,
    single_factorize::Bool=true,
)
    wandb_run_name = "RBD_seed-$(seed)_kind-$(kind)_minibatch-$(minibatch_epochs)_\
                      fullbatch-$(fullbatch_maxiters)_nhid-$(nhidden)_hdim-$(hidden_dims)"
    if occursin("stabilized", kind)
        wandb_run_name *= "_gamma-$(gamma)"
    end
    if !single_factorize
        wandb_run_name *= "_robust"
    end

    model = Chain(
        Dense(3 => hidden_dims, gelu),
        [Dense(hidden_dims => hidden_dims, gelu) for _ in 1:(nhidden - 1)]...,
        Dense(hidden_dims => 3),
    )

    original_kind = kind
    constraints_in_loss = startswith(string(kind), "soft_constraints")
    kind = constraints_in_loss ? string(kind)[(length("soft_constraints") + 2):end] : kind

    (target_points, target_tsteps, target_points_gt, target_tsteps_gt) = generate_training_data_rigid_body()

    if kind == "vanilla"
        node = NeuralODE(model, extrema(target_tsteps), solver; ode_solver_options...)
    elseif kind == "projected"
        node = ManifoldProjectedNeuralODE(
            model,
            constraints,
            extrema(target_tsteps),
            solver;
            manifold_jacobian=single_factorize ? constraints_jacobian : nothing,
            jacobian_ad=AutoForwardDiff(),
            projection_kwargs=(; abstol=1e-4, single_factorize=false),
            ode_solver_options...,
        )
    elseif kind == "stabilized"
        node = StabilizedNeuralODE(
            model,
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

    if only_model
        return ArbitraryTimeNeuralODE(node)
    end

    return train_model(
        Symbol(original_kind),
        (target_points, target_tsteps, target_points_gt, target_tsteps_gt),
        node;
        seed,
        minibatch_epochs,
        fullbatch_maxiters,
        expt_dir=joinpath(@__DIR__, "..", "results", "rigid_body"),
        constraints=constraints,
        gamma,
        wandb_run_name,
        single_factorize,
    )
end

begin
    # model_vanilla, ps_vanilla = main("vanilla")
    model_soft_constraints_vanilla, ps_soft_constraints_vanilla = main(
        "soft_constraints_vanilla"
    )
    model_projected, ps_projected = main("projected")
    model_stabilized, ps_stabilized = main("stabilized")
    model_stabilized2, ps_stabilized2 = main("stabilized"; gamma=2.0f0)
    model_projected2, ps_projected2 = main("projected"; single_factorize=false)
end
