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

# x1, y1, x2, y2, vx1, vy1, vx2, vy2

function initial_conditions(rng::AbstractRNG, ::Type{T}, N::Int) where {T}
    r0 = rand(rng, T, N) .+ T(0.5)
    θ0 = rand(rng, T, N) .* T(2π) .- T(π)
    v0 = rand(rng, T, N) .* T(0.3) .+ T(0.7) .* (T(0.5) ./ r0 .^ T(0.5))
    x0 = r0 .* cos.(θ0)
    y0 = r0 .* sin.(θ0)
    vx0 = -v0 .* sin.(θ0)
    vy0 = v0 .* cos.(θ0)
    return stack((x0, y0, -x0, -y0, vx0, vy0, -vx0, -vy0); dims=1)
end

function two_body_problem(u, p, t)
    r1, r2 = u[1:2, :], u[3:4, :]
    dist = sum(abs2, r1 .- r2, dims=1) .^ (3 / 2)
    inv_dist = inv.(dist .+ eltype(dist)(1e-6))
    a1 = inv_dist .* (r2 .- r1)
    a2 = -a1
    return vcat(u[5:end, :], a1, a2)
end

function constraints(u::AbstractMatrix{T}, t) where {T}
    # energy
    energy =
        T(0.5) .* sum(abs2, u[5:end, :], dims=1) .-
        inv.(sqrt.(sum(abs2, u[1:2, :] .- u[3:4, :], dims=1) .+ 1f-6))

    # x-momentum
    xmom = u[5:5, :] .+ u[7:7, :]

    # y-momentum
    ymom = u[6:6, :] .+ u[8:8, :]

    # angular momentum
    angular_mom =
        u[1:1, :] .* u[6:6, :] .- u[2:2, :] .* u[5:5, :] .+ u[3:3, :] .* u[8:8, :] .-
        u[4:4, :] .* u[7:7, :]

    return vcat(energy, xmom, ymom, angular_mom)
end

# function constraints_jacobian(u::AbstractMatrix{T}, _) where {T}
# end

function generate_training_data_tbp_v2(; N::Int=64, T::Type{<:AbstractFloat}=Float64)
    return generate_training_data(
        "two_body_problem_v2";
        N,
        T,
        constraints,
        ode_fn=two_body_problem,
        initial_conditions,
        get_training_tspan=u0 -> (0.0f0, eltype(u0)(6.8)),
        # constraints_jacobian,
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
    wandb_run_name = "TBPV2_seed-$(seed)_kind-$(kind)_minibatch-$(minibatch_epochs)_\
                      fullbatch-$(fullbatch_maxiters)_nhid-$(nhidden)_hdim-$(hidden_dims)"
    if occursin("stabilized", kind)
        wandb_run_name *= "_gamma-$(gamma)"
    end

    base_model = Chain(
        Dense(8 => hidden_dims, gelu),
        [Dense(hidden_dims => hidden_dims, gelu) for _ = 1:(nhidden-1)]...,
        Dense(hidden_dims => 4),
    )
    second_order_model = SecondOrderDynamics(base_model)

    constraints_in_loss = startswith(string(kind), "soft_constraints")
    kind = constraints_in_loss ? Symbol(string(kind)[18:end]) : kind

    (target_points, target_tsteps, target_points_gt, target_tsteps_gt) =
        generate_training_data_tbp_v2()

    pretrain_node =
        NeuralODE(second_order_model, extrema(target_tsteps), solver; ode_solver_options...)
    if kind == "vanilla"
        node, pretrain_node = pretrain_node, nothing
    elseif kind == "projected"
        node = ManifoldProjectedNeuralODE(
            second_order_model,
            constraints,
            extrema(target_tsteps),
            solver;
            # manifold_jacobian=constraints_jacobian,
            jacobian_ad=AutoForwardDiff(),
            projection_kwargs=(; abstol=1e-2, single_factorize=true),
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
        expt_dir=joinpath(@__DIR__, "..", "results", "two_body_problem_v2"),
        constraints=constraints,
        gamma,
        wandb_run_name,
        # pretrain_node,
        time_length_each=8,
    )
end
