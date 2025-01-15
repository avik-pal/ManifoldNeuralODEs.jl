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
    e = (1 // 2) .+ (rand(rng, T, N) ./ 5) # eccentricity drawn from [0.5, 0.7]
    return stack((1 .- e, zeros(T, N), zeros(T, N), sqrt.((1 .+ e) ./ (1 .- e))); dims=1)
end

function two_body_problem(u, p, t)
    q1, q2, p1, p2 = eachrow(u)
    denom = (q1 .^ 2 .+ q2 .^ 2) .^ (3 // 2)
    return stack((p1, p2, -q1 ./ denom, -q2 ./ denom); dims=1)
end

function hamiltonian(u::AbstractMatrix{T}) where {T}
    q1, q2, p1, p2 = eachrow(u)
    return @. T(1 // 2) * (p1^2 + p2^2) - T(1) / sqrt(q1^2 + q2^2)
end

function constraints(u::AbstractMatrix{T}, _) where {T}
    q1, q2, p1, p2 = eachrow(u)
    return reshape(q1 .* p2 .- q2 .* p1, 1, :)
end

function constraints_jacobian(u::AbstractMatrix{T}, _) where {T}
    q1, q2, p1, p2 = eachrow(u)
    q1 = reshape(q1, 1, size(q1)...)
    q2 = reshape(q2, 1, size(q2)...)
    p1 = reshape(p1, 1, size(p1)...)
    p2 = reshape(p2, 1, size(p2)...)
    return ArrayInterface.aos_to_soa(reshape(vcat(p2, -p1, -q2, q1), 1, 4, :))
end

function generate_training_data_tbp(; N::Int=64, T::Type{<:AbstractFloat}=Float64)
    return generate_training_data(
        "two_body_problem";
        N,
        T,
        constraints,
        ode_fn=two_body_problem,
        initial_conditions,
        get_training_tspan=u0 -> begin
            H = hamiltonian(u0)
            period = maximum(@. 2π * (2 * abs(H))^(-3 / 2)) + 0.1f0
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
    hidden_dims::Int=64,
    solver=Tsit5(),
    gamma=0.05f0,
    ode_solver_options=(; abstol=1e-5, reltol=1e-3, save_everystep=false, verbose=false),
)
    wandb_run_name = "TBP_seed-$(seed)_kind-$(kind)_minibatch-$(minibatch_epochs)_\
                      fullbatch-$(fullbatch_maxiters)_nhid-$(nhidden)_hdim-$(hidden_dims)"
    if occursin("stabilized", kind)
        wandb_run_name *= "_gamma-$(gamma)"
    end

    base_model = Chain(
        Dense(4 => hidden_dims, gelu),
        [Dense(hidden_dims => hidden_dims, gelu) for _ = 1:(nhidden-1)]...,
        Dense(hidden_dims => 2),
    )
    second_order_model = SecondOrderDynamics(base_model)

    constraints_in_loss = startswith(string(kind), "soft_constraints")
    kind = constraints_in_loss ? Symbol(string(kind)[18:end]) : kind

    (target_points, target_tsteps, target_points_gt, target_tsteps_gt) =
        generate_training_data_tbp()

    if kind == "vanilla"
        node = NeuralODE(
            second_order_model,
            extrema(target_tsteps),
            solver;
            ode_solver_options...,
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
        expt_dir=joinpath(@__DIR__, "..", "results", "two_body_problem"),
        constraints=constraints,
        gamma,
        wandb_run_name,
    )
end
