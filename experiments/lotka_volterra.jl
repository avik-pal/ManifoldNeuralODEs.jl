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
using JLD2, BenchmarkTools, RollingFunctions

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

function constraints(u::AbstractMatrix{T}, _) where {T}
    x, y = eachrow(u)
    return reshape(x .- NaNMath.log.(x) .+ y .- NaNMath.log.(y), 1, :)
end

function constraints_jacobian(u::AbstractMatrix{T}, _) where {T}
    x, y = eachrow(u)
    x = reshape(x, 1, 1, :)
    y = reshape(y, 1, 1, :)
    return ArrayInterface.aos_to_soa(hcat(1 .- inv.(x), 1 .- inv.(y)))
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

function main(
    kind::String="projected";
    seed::Int=1234,
    minibatch_epochs::Int=500,
    fullbatch_maxiters::Int=250,
    # Model options
    nhidden::Int=3,
    hidden_dims::Int=16,
    solver=Tsit5(),
    gamma=0.05f0,
    ode_solver_options=(; abstol=1e-5, reltol=1e-3, save_everystep=false, verbose=false),
    only_model::Bool=false,
)
    wandb_run_name = "LV_seed-$(seed)_kind-$(kind)_minibatch-$(minibatch_epochs)_\
                      fullbatch-$(fullbatch_maxiters)_nhid-$(nhidden)_hdim-$(hidden_dims)"
    if occursin("stabilized", kind)
        wandb_run_name *= "_gamma-$(gamma)"
    end

    indims = kind == "mass_matrix" ? 3 : 2
    base_model = Chain(
        Dense(indims => hidden_dims, tanh),
        [Dense(hidden_dims => hidden_dims, tanh) for _ in 1:(nhidden - 1)]...,
        Dense(hidden_dims => 2),
    )

    original_kind = kind
    constraints_in_loss = startswith(string(kind), "soft_constraints")
    kind = constraints_in_loss ? string(kind)[(length("soft_constraints") + 2):end] : kind

    (target_points, target_tsteps, target_points_gt, target_tsteps_gt) = generate_training_data_lv()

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
    elseif kind == "mass_matrix"
        node = MassMatrixNeuralODE(
            base_model,
            constraints,
            extrema(target_tsteps),
            Rodas5P(; autodiff=false);
            nconstraints=1,
            nstates=2,
            ode_solver_options...,
        )
        pretrain_node = node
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
        no_l_bfgs=true, # not needed in this case
        expt_dir=joinpath(@__DIR__, "..", "results", "lotka_volterra"),
        constraints=constraints,
        gamma,
        wandb_run_name,
        pretrain_node,
        only_minibatch=true,
    )
end

model_vanilla, ps_vanilla = main("vanilla")
# model_soft_constraints_vanilla, ps_soft_constraints_vanilla = main(
#     "soft_constraints_vanilla"
# ) # Fails due to NaN in the loss
model_projected, ps_projected = main("projected")
model_stabilized, ps_stabilized = main("stabilized")
# model_mass_matrix, ps_mass_matrix = main("mass_matrix")

function load_ckpt(path, args...; kwargs...)
    model = main(args...; kwargs..., only_model=true)
    @set! model.node.kwargs = (; model.node.kwargs..., maxiters=100000)
    data = jldopen(path, "r")
    return StatefulLuxLayer{true}(model, data["ps_ckpt"], data["st_ckpt"])
end

model_vanilla = load_ckpt(
    joinpath(@__DIR__, "../results/lotka_volterra/seed-1234_kind-vanilla/model_best.jld2"),
    "vanilla",
)

model_projected = load_ckpt(
    joinpath(
        @__DIR__, "../results/lotka_volterra/seed-1234_kind-projected/model_best.jld2"
    ),
    "projected",
)

model_stabilized = load_ckpt(
    joinpath(
        @__DIR__,
        "../results/lotka_volterra/seed-1234_kind-stabilized_gamma-0.05/model_best.jld2",
    ),
    "stabilized",
)

u0 = initial_conditions(StableRNG(2), Float64, 256)
ts = 0.0f0:0.1f0:1000.0f0

prob = ODEProblem(lotka_volterra, u0, (first(ts), last(ts)), nothing)
constraints_corrected = (u, t) -> constraints(u, t) .- constraints(u0, 0.0)
gt_predictions =
    solve(
        prob,
        Vern9();
        abstol=1e-9,
        reltol=1e-9,
        callback=SimpleManifoldProjection(
            constraints_corrected; save=false, constraints_jacobian
        ),
        saveat=step(ts),
    ).u

vanilla_predictions = model_vanilla((u0, ts)).u;
# 0.03661890277734375
@belapsed($model_vanilla(($u0, $ts))) / size(u0, 2)

projected_predictions = model_projected((u0, ts)).u;
# 0.0758801495234375
@belapsed($model_projected(($u0, $ts))) / size(u0, 2)

stabilized_predictions = model_stabilized((u0, ts)).u;
# 0.05069843448046875
@belapsed($model_stabilized(($u0, $ts))) / size(u0, 2)

function plot_predator_prey!(ax, predictions, colors)
    predictions = stack(predictions)
    for i in 1:min(4, size(predictions, 2))
        color = colors[i]
        lines!(ax, predictions[1, i, :], predictions[2, i, :]; color, linewidth=2)
    end
    return nothing
end

begin
    fig = Figure(; size=(500 * 3, 500))
    colors = cgrad(:tableau_20, min(4, size(u0, 2)); categorical=true)

    ax_kwargs = (;
        titlesize=22,
        titlegap=10,
        xticksize=20,
        yticksize=20,
        xticklabelsize=20,
        yticklabelsize=20,
        xtickwidth=2.5,
        ytickwidth=2.5,
        spinewidth=2.5,
        xlabelsize=22,
        ylabelsize=22,
    )

    ax = CairoMakie.Axis(
        fig[1, 1];
        title="Ground Truth",
        ylabel="Predator",
        xlabel="Prey",
        aspect=1,
        ax_kwargs...,
    )
    plot_predator_prey!(ax, gt_predictions, colors)

    ax = CairoMakie.Axis(
        fig[1, 2]; title="Vanilla Neural ODE", xlabel="Prey", aspect=1, ax_kwargs...
    )
    hideydecorations!(ax; grid=false)
    plot_predator_prey!(ax, vanilla_predictions, colors)

    ax = CairoMakie.Axis(
        fig[1, 3]; title="Stabilized Neural ODE", xlabel="Prey", aspect=1, ax_kwargs...
    )
    hideydecorations!(ax; grid=false)
    plot_predator_prey!(ax, stabilized_predictions, colors)

    ax = CairoMakie.Axis(
        fig[1, 4];
        title="Projected Neural ODE (Ours)",
        ylabel="Predator",
        xlabel="Prey",
        aspect=1,
        ax_kwargs...,
    )
    hideydecorations!(ax; grid=false)
    plot_predator_prey!(ax, projected_predictions, colors)

    fig
end

save(
    joinpath(@__DIR__, "..", "results", "lotka_volterra", "lv_trajectories_single_row.pdf"),
    fig,
)

# Metrics
errors_vanilla = error_norm_slice.(vanilla_predictions, gt_predictions)
errors_projected = error_norm_slice.(projected_predictions, gt_predictions)
errors_stabilized = error_norm_slice.(stabilized_predictions, gt_predictions)

constraints_error_vanilla = mean.(abs2, constraints_corrected.(vanilla_predictions, ts))
constraints_error_projected = mean.(abs2, constraints_corrected.(projected_predictions, ts))
constraints_error_stabilized =
    mean.(abs2, constraints_corrected.(stabilized_predictions, ts))

begin
    fig = Figure(; size=(1000, 500))
    colors = cgrad(:tableau_20, 3; categorical=true)
    W = 250

    ax = CairoMakie.Axis(
        fig[1, 1]; xlabel="Time", ylabel="Relative Abs. Error (Log Scale)", title="States", yscale=log10, ax_kwargs...
    )
    l3 = lines!(ax, ts, runmean(errors_projected, W); color=colors[1], linewidth=2)
    l1 = lines!(ax, ts, runmean(errors_vanilla, W); color=colors[2], linewidth=2)
    l2 = lines!(ax, ts, runmean(errors_stabilized, W); color=colors[3], linewidth=2)
    axislegend(
        ax,
        [l1, l2, l3],
        ["Vanilla Neural ODE", "Stabilized Neural ODE", "Projected Neural ODE (Ours)"];
        position=:rb,
    )
    ylims!(ax, (1e-4, 5.0))

    ax = CairoMakie.Axis(
        fig[1, 2];
        xlabel="Time",
        ylabel="Abs. Error (Log Scale)",
        yscale=log10,
        title="Constraints",
        yaxisposition=:right,
        ax_kwargs...,
    )
    l1 = lines!(
        ax,
        ts[2:end],
        runmean(constraints_error_vanilla, W)[2:end];
        color=colors[2],
        linewidth=2,
    )
    l2 = lines!(
        ax,
        ts[2:end],
        runmean(constraints_error_stabilized, W)[2:end];
        color=colors[3],
        linewidth=2,
    )
    l3 = lines!(
        ax,
        ts[2:end],
        runmean(constraints_error_projected, W)[2:end];
        color=colors[1],
        linewidth=2,
    )
    # axislegend(
    #     ax,
    #     [l1, l2, l3],
    #     ["Vanilla Neural ODE", "Stabilized Neural ODE", "Projected Neural ODE (Ours)"];
    #     position=:rb,
    # )

    fig
end

save(
    joinpath(@__DIR__, "..", "results", "lotka_volterra", "lv_relative_error_plots.pdf"),
    fig,
)

JLD2.jldsave(
    joinpath(@__DIR__, "..", "results", "lotka_volterra", "plotdata.jld2");
    gt_predictions,
    vanilla_predictions,
    # soft_constraints_vanilla_predictions,
    projected_predictions,
    # projected_robust_predictions,
    stabilized_predictions,
    # stabilized_2_predictions,
    errors_vanilla,
    # errors_soft_constraints_vanilla,
    errors_projected,
    # errors_projected_robust,
    errors_stabilized,
    # errors_stabilized_2,
    constraints_error_vanilla,
    # constraints_error_soft_constraints_vanilla,
    constraints_error_projected,
    # constraints_error_projected_robust,
    constraints_error_stabilized,
    # constraints_error_stabilized_2,
)
