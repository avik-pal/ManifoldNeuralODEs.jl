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

const probname = splitext(basename(@__FILE__))[1]
const fname = Symbol(probname)
const gen_training_data_name = Symbol(:generate_training_data_, probname)

function initial_conditions(rng::AbstractRNG, ::Type{T}, N::Int) where {T}
    θ₀ = T(π / 4) .+ T(π / 8) .* rand(rng, T, 1, N)
    return vcat(θ₀, -θ₀, θ₀)
end

function endpoint(u::AbstractMatrix{T}) where {T}
    θ₁, θ₂, θ₃ = u[1:1, :], u[2:2, :], u[3:3, :]
    return vcat(cos.(θ₁) .+ cos.(θ₂) .+ cos.(θ₃), sin.(θ₁) .+ sin.(θ₂) .+ sin.(θ₃))
end

pose(t::T) where {T} = reshape(T[-sinpi(2t) / 2π, 0.0], 2, 1, 1)
dpose(t::T) where {T} = reshape(T[-cospi(2t), 0.0], 2, 1, 1)

@eval function $(fname)(u::AbstractMatrix{T}, p, t) where {T}
    G1 = reshape(-sin.(u), 1, 3, size(u, 2))
    G2 = reshape(cos.(u), 1, 3, size(u, 2))
    G = vcat(G1, G2) # 2 x 3 x N

    G_adj = batched_adjoint(G) # 3 x 2 x N
    GG_adj_inv = BatchedOps.pinv(batched_mul(G, G_adj)) # 2 x 2 x N
    tmp = batched_mul(G_adj, GG_adj_inv) # 3 x 2 x N
    tmp2 = batched_mul(tmp, dpose(t)) # 3 x 1 x N
    return reshape(tmp2, 3, size(u, 2))
end

function constraints(u::AbstractMatrix{T}, t) where {T}
    return endpoint(u) .- pose(t)[:, 1, :]
end

function constraints_jacobian(u::AbstractMatrix{T}, _) where {T}
    return vcat(-reshape(sin.(u), 1, 3, size(u, 2)), reshape(cos.(u), 1, 3, size(u, 2)))
end

@eval function $(gen_training_data_name)(; N::Int=64, T::Type{<:AbstractFloat}=Float64)
    return generate_training_data(
        $(probname);
        N,
        T,
        constraints,
        ode_fn=$(fname),
        initial_conditions,
        get_training_tspan=u0 -> (0.0f0, eltype(u0)(5.0)),
        constraints_jacobian,
        long_tspan=(0.0f0, 100.0f0),
        err_tol=1e-6,
        solver_full=Vern7(),
        long_sol_kwargs=(; abstol=1e-6, reltol=1e-6),
    )
end

struct RobotArmModel{M} <: AbstractLuxWrapperLayer{:model}
    model::M
end

LuxCore.apply(m::RobotArmModel, x::ManifoldNeuralODEs.ArrayWithTime, ps, st) = m(x, ps, st)

function (m::RobotArmModel)(x::ManifoldNeuralODEs.ArrayWithTime, ps, st)
    u, t = x.array, x.time
    θ₁, θ₂, θ₃ = u[1:1, :], u[2:2, :], u[3:3, :]
    y = vcat(
        cos.(θ₁),
        cos.(θ₂),
        cos.(θ₃),
        sin.(θ₁),
        sin.(θ₂),
        sin.(θ₃),
        repeat(dpose(t)[:, 1, :], 1, size(u, 2)),
    )
    res, st = m.model(y, ps, st)
    return ManifoldNeuralODEs.ArrayWithTime(res, t), st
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
    wandb_run_name = "$(probname)_seed-$(seed)_kind-$(kind)_minibatch-$(minibatch_epochs)_\
                      fullbatch-$(fullbatch_maxiters)_nhid-$(nhidden)_hdim-$(hidden_dims)"
    if occursin("stabilized", kind)
        wandb_run_name *= "_gamma-$(gamma)"
    end
    if !single_factorize
        wandb_run_name *= "_robust"
    end

    model = Chain(
        Dense(8 => hidden_dims, gelu),
        [Dense(hidden_dims => hidden_dims, gelu) for _ in 1:(nhidden - 1)]...,
        Dense(hidden_dims => 3),
    )
    model = RobotArmModel(model)

    original_kind = kind
    constraints_in_loss = startswith(string(kind), "soft_constraints")
    kind = constraints_in_loss ? string(kind)[(length("soft_constraints") + 2):end] : kind

    (target_points, target_tsteps, target_points_gt, target_tsteps_gt) = eval(
        gen_training_data_name
    )()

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
            projection_kwargs=(; abstol=1e-4, single_factorize),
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
        expt_dir=joinpath(@__DIR__, "..", "results", probname),
        constraints=constraints,
        gamma,
        wandb_run_name,
        single_factorize,
    )
end

begin
    model_vanilla, ps_vanilla = main("vanilla")
    model_soft_constraints_vanilla, ps_soft_constraints_vanilla = main(
        "soft_constraints_vanilla"
    )
    model_projected, ps_projected = main("projected")
    model_stabilized, ps_stabilized = main("stabilized")
    model_stabilized2, ps_stabilized2 = main("stabilized"; gamma=2.0f0)
    model_projected2, ps_projected2 = main("projected"; single_factorize=false)
end
