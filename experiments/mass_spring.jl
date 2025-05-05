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
using JLD2, BenchmarkTools, RollingFunctions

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

# @main 
function main(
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
    only_model::Bool=false,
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

    original_kind = kind
    constraints_in_loss = startswith(string(kind), "soft_constraints")
    kind = constraints_in_loss ? string(kind)[(length("soft_constraints") + 2):end] : kind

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
        expt_dir=joinpath(@__DIR__, "..", "results", "mass_spring"),
        constraints=constraints,
        gamma,
        wandb_run_name,
    )
end

model_soft_constraints_vanilla, ps_soft_constraints_vanilla = main(
    "soft_constraints_vanilla"
)
model_projected, ps_projected = main("projected")
model_stabilized, ps_stabilized = main("stabilized")
model_vanilla, ps_vanilla = main("vanilla")

function load_ckpt(path, args...; kwargs...)
    model = main(args...; kwargs..., only_model=true)
    @set! model.node.kwargs = (; model.node.kwargs..., maxiters=100000)
    data = jldopen(path, "r")
    return StatefulLuxLayer{true}(model, data["ps_ckpt"], data["st_ckpt"])
end

model_vanilla = load_ckpt(
    joinpath(@__DIR__, "../results/mass_spring/seed-1234_kind-vanilla/model_best.jld2"),
    "vanilla",
)

model_soft_constraints_vanilla = load_ckpt(
    joinpath(
        @__DIR__,
        "../results/mass_spring/seed-1234_kind-soft_constraints_vanilla/model_best.jld2",
    ),
    "soft_constraints_vanilla",
)

model_stabilized = load_ckpt(
    joinpath(
        @__DIR__,
        "../results/mass_spring/seed-1234_kind-stabilized_gamma-0.05/model_best.jld2",
    ),
    "stabilized",
)

model_projected_single_factorize = load_ckpt(
    joinpath(@__DIR__, "../results/mass_spring/seed-1234_kind-projected/model_best.jld2"),
    "projected",
)

u0 = initial_conditions(StableRNG(2), Float64, 256)
ts = 0.0f0:0.1f0:1000.0f0

prob = ODEProblem(mass_spring, u0, (first(ts), last(ts)), nothing)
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
@belapsed($model_vanilla(($u0, $ts))) / size(u0, 2) # 0.0376037385625
# # 126.415 ms (2210574 allocations: 219.37 MiB)
# @btime $model_vanilla(($u0, $ts));

soft_constraints_vanilla_predictions = model_soft_constraints_vanilla((u0, ts)).u;
@belapsed($model_soft_constraints_vanilla(($u0, $ts))) / size(u0, 2) # 0.0374556161875
# # 129.294 ms (2210355 allocations: 219.35 MiB)
# @btime $model_soft_constraints_vanilla(($u0, $ts));

projected_predictions = model_projected_single_factorize((u0, ts)).u;
@belapsed($model_projected_single_factorize(($u0, $ts))) / size(u0, 2)
# # 232.514 ms (4365769 allocations: 379.16 MiB)
# @btime $model_projected_single_factorize(($u0, $ts));

stabilized_predictions = model_stabilized((u0, ts)).u;
@belapsed($model_stabilized(($u0, $ts))) / size(u0, 2)
# # 476.884 ms (3410739 allocations: 292.62 MiB)
# @btime $model_stabilized(($u0, $ts));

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

function plot_xy!(ax, predictions, colors)
    predictions = stack(predictions)
    for i in 1:min(4, size(predictions, 2))
        color = colors[i]
        lines!(ax, predictions[1, i, :], predictions[2, i, :]; color, linewidth=2)
    end
    return nothing
end

begin
    fig = Figure(; size=(500 * 3.5, 500))
    colors = cgrad(:tableau_20, min(4, size(u0, 2)); categorical=true)

    ax = CairoMakie.Axis(
        fig[1, 1]; title="Ground Truth", ylabel=L"v", xlabel=L"x", aspect=1, ax_kwargs...
    )
    plot_xy!(ax, gt_predictions, colors)

    ax = CairoMakie.Axis(
        fig[1, 2]; title="Vanilla Neural ODE", xlabel=L"x", aspect=1, ax_kwargs...
    )
    hideydecorations!(ax; grid=false)
    plot_xy!(ax, vanilla_predictions, colors)

    ax = CairoMakie.Axis(
        fig[1, 3];
        title="Vanilla Neural ODE\nwith Soft Constraints",
        xlabel=L"x",
        aspect=1,
        ax_kwargs...,
    )
    hideydecorations!(ax; grid=false)
    plot_xy!(ax, soft_constraints_vanilla_predictions, colors)

    ax = CairoMakie.Axis(
        fig[1, 4]; title="Stabilized Neural ODE", xlabel=L"x", aspect=1, ax_kwargs...
    )
    hideydecorations!(ax; grid=false)
    plot_xy!(ax, stabilized_predictions, colors)

    ax = CairoMakie.Axis(
        fig[1, 5];
        title="Projected Neural ODE (Ours)",
        ylabel="Predator",
        xlabel=L"x",
        aspect=1,
        ax_kwargs...,
    )
    hideydecorations!(ax; grid=false)
    plot_xy!(ax, projected_predictions, colors)

    fig
end

save(
    joinpath(@__DIR__, "..", "results", "mass_spring", "ms_trajectories_single_row.pdf"),
    fig,
)

# Metrics
errors_vanilla = error_norm_slice.(vanilla_predictions, gt_predictions)
errors_soft_constraints_vanilla =
    error_norm_slice.(soft_constraints_vanilla_predictions, gt_predictions)
errors_projected = error_norm_slice.(projected_predictions, gt_predictions)
errors_stabilized = error_norm_slice.(stabilized_predictions, gt_predictions)

constraints_error_vanilla = mean.(abs2, constraints_corrected.(vanilla_predictions, ts))
constraints_error_projected = mean.(abs2, constraints_corrected.(projected_predictions, ts))
constraints_error_stabilized =
    mean.(abs2, constraints_corrected.(stabilized_predictions, ts))
constraints_error_soft_constraints_vanilla =
    mean.(abs2, constraints_corrected.(soft_constraints_vanilla_predictions, ts))

begin
    fig = Figure(; size=(1000, 500))
    colors = cgrad(:tableau_20, 4; categorical=true)
    W = 250

    ax = CairoMakie.Axis(
        fig[1, 1];
        xlabel="Time",
        ylabel="Relative Abs. Error (Log Scale)",
        title="States",
        yscale=log10,
        ax_kwargs...,
    )
    l3 = lines!(ax, ts, runmean(errors_projected, W); color=colors[1], linewidth=2)
    l1 = lines!(ax, ts, runmean(errors_vanilla, W); color=colors[2], linewidth=2)
    l2 = lines!(ax, ts, runmean(errors_stabilized, W); color=colors[3], linewidth=2)
    l4 = lines!(
        ax, ts, runmean(errors_soft_constraints_vanilla, W); color=colors[4], linewidth=2
    )
    ylims!(ax, (0.01, 100))
    axislegend(
        ax,
        [l1, l4, l2, l3],
        [
            "Vanilla Neural ODE",
            "Vanilla Neural ODE with Soft Constraints",
            "Stabilized Neural ODE",
            "Projected Neural ODE (Ours)",
        ];
        position=:lt,
    )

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
    l4 = lines!(
        ax,
        ts[2:end],
        runmean(constraints_error_soft_constraints_vanilla, W)[2:end];
        color=colors[4],
        linewidth=2,
    )

    fig
end

save(joinpath(@__DIR__, "..", "results", "mass_spring", "ms_relative_error_plots.pdf"), fig)

JLD2.jldsave(
    joinpath(@__DIR__, "..", "results", "mass_spring", "plotdata.jld2");
    gt_predictions,
    vanilla_predictions,
    soft_constraints_vanilla_predictions,
    projected_predictions,
    # projected_robust_predictions,
    stabilized_predictions,
    # stabilized_2_predictions,
    errors_vanilla,
    errors_soft_constraints_vanilla,
    errors_projected,
    # errors_projected_robust,
    errors_stabilized,
    # errors_stabilized_2,
    constraints_error_vanilla,
    constraints_error_soft_constraints_vanilla,
    constraints_error_projected,
    # constraints_error_projected_robust,
    constraints_error_stabilized,
    # constraints_error_stabilized_2,
)
