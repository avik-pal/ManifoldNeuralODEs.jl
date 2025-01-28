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
    return rand(rng, T, 4, N) .* 2 .- 1
end

function nonlinear_spring_2d(u, p, t)
    pos = u[1:2, :]
    dist = sum(abs2.(pos); dims=1)
    acc = -pos .* dist
    return vcat(u[3:4, :], acc)
end

function constraints(u::AbstractMatrix{T}, _) where {T}
    kenergy = (u[3:3, :] .^ 2 .+ u[4:4, :] .^ 2) ./ 2
    penergy = ((u[1:1, :] .^ 2 .+ u[2:2, :] .^ 2) .^ 2) ./ 4
    angmom = u[1:1, :] .* u[4:4, :] .- u[2:2, :] .* u[3:3, :]
    return ArrayInterface.aos_to_soa(vcat(kenergy .+ penergy, angmom))
end

function constraints_jacobian(u::AbstractMatrix{T}, t) where {T}
    penergy_part = (u[1:1, :] .^ 2 .+ u[2:2, :] .^ 2)
    energy_jac = reshape(vcat(penergy_part .* u[1:2, :], u[3:4, :]), 1, 4, :)
    angmom_jac = reshape(vcat(u[4:4, :], -u[3:3, :], -u[2:2, :], u[1:1, :]), 1, 4, :)
    return ArrayInterface.aos_to_soa(vcat(energy_jac, angmom_jac))
end

function generate_training_data_nonlinear_spring2d(;
    N::Int=64, T::Type{<:AbstractFloat}=Float64
)
    return generate_training_data(
        "nonlinear_spring_2d";
        N,
        T,
        constraints,
        ode_fn=nonlinear_spring_2d,
        initial_conditions,
        get_training_tspan=u0 -> (0.0f0, eltype(u0)(10.0)),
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
    hidden_dims::Int=32,
    solver=Tsit5(),
    gamma=0.05f0,
    ode_solver_options=(; abstol=1e-3, reltol=1e-3, save_everystep=false, verbose=false),
)
    wandb_run_name = "NlSpring_seed-$(seed)_kind-$(kind)_minibatch-$(minibatch_epochs)_\
                      fullbatch-$(fullbatch_maxiters)_nhid-$(nhidden)_hdim-$(hidden_dims)"
    if occursin("stabilized", kind)
        wandb_run_name *= "_gamma-$(gamma)"
    end

    base_model = Chain(
        Dense(4 => hidden_dims, gelu),
        [Dense(hidden_dims => hidden_dims, gelu) for _ in 1:(nhidden - 1)]...,
        Dense(hidden_dims => 2),
    )
    second_order_model = SecondOrderDynamics(base_model)

    constraints_in_loss = startswith(string(kind), "soft_constraints")
    kind = constraints_in_loss ? Symbol(string(kind)[18:end]) : kind

    (target_points, target_tsteps, target_points_gt, target_tsteps_gt) = generate_training_data_nonlinear_spring2d()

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
            # manifold_jacobian=constraints_jacobian,
            jacobian_ad=AutoForwardDiff(),
            projection_kwargs=(; abstol=1e-4, single_factorize=false),
            ode_solver_options...,
        )
    elseif kind == "stabilized"
        node = StabilizedNeuralODE(
            second_order_model,
            constraints,
            gamma,
            extrema(target_tsteps),
            solver;
            # manifold_jacobian=constraints_jacobian,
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
        expt_dir=joinpath(@__DIR__, "..", "results", "nonlinear_spring_2d"),
        constraints=constraints,
        gamma,
        wandb_run_name,
    )
end
