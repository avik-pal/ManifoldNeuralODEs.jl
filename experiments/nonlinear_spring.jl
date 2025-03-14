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

# @main
function main(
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
    single_factorize::Bool=true,
    only_model::Bool=false,
)
    wandb_run_name = "NlSpring_seed-$(seed)_kind-$(kind)_minibatch-$(minibatch_epochs)_\
                      fullbatch-$(fullbatch_maxiters)_nhid-$(nhidden)_hdim-$(hidden_dims)"
    if occursin("stabilized", kind)
        wandb_run_name *= "_gamma-$(gamma)"
    end
    if !single_factorize
        wandb_run_name *= "_robust"
    end

    base_model = Chain(
        Dense(4 => hidden_dims, gelu),
        [Dense(hidden_dims => hidden_dims, gelu) for _ in 1:(nhidden - 1)]...,
        Dense(hidden_dims => 2),
    )
    second_order_model = SecondOrderDynamics(base_model)

    original_kind = kind
    constraints_in_loss = startswith(string(kind), "soft_constraints")
    kind = constraints_in_loss ? string(kind)[(length("soft_constraints") + 2):end] : kind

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
            manifold_jacobian=single_factorize ? constraints_jacobian : nothing,
            jacobian_ad=AutoForwardDiff(),
            projection_kwargs=(; abstol=1e-4, single_factorize),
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
        expt_dir=joinpath(@__DIR__, "..", "results", "nonlinear_spring_2d"),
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
    model_projected, ps_projected = main("projected") # failed
    model_stabilized, ps_stabilized = main("stabilized")
    model_stabilized2, ps_stabilized2 = main("stabilized"; gamma=2.0f0)
    model_projected2, ps_projected2 = main("projected"; single_factorize=false)
end

function load_ckpt(path, args...; kwargs...)
    model = main(args...; kwargs..., only_model=true)
    @set! model.node.kwargs = (; model.node.kwargs..., maxiters=100000)
    data = jldopen(path, "r")
    return StatefulLuxLayer{true}(model, data["ps_ckpt"], data["st_ckpt"])
end

model_vanilla = load_ckpt(
    joinpath(
        @__DIR__, "../results/nonlinear_spring_2d/seed-1234_kind-vanilla/model_best.jld2"
    ),
    "vanilla",
)

model_soft_constraints_vanilla = load_ckpt(
    joinpath(
        @__DIR__,
        "../results/nonlinear_spring_2d/seed-1234_kind-soft_constraints_vanilla/model_best.jld2",
    ),
    "soft_constraints_vanilla",
)

model_stabilized = load_ckpt(
    joinpath(
        @__DIR__,
        "../results/nonlinear_spring_2d/seed-1234_kind-stabilized_gamma-0.05/model_best.jld2",
    ),
    "stabilized",
)

model_stabilized_2 = load_ckpt(
    joinpath(
        @__DIR__,
        "../results/nonlinear_spring_2d/seed-1234_kind-stabilized_gamma-2.0/model_best.jld2",
    ),
    "stabilized";
    gamma=2.0,
)

# model_projected_single_factorize = load_ckpt(
#     joinpath(
#         @__DIR__, "../results/nonlinear_spring_2d/seed-1234_kind-projected/model_best.jld2"
#     ),
#     "projected";
#     single_factorize=true,
# )

model_projected_robust = load_ckpt(
    joinpath(
        @__DIR__,
        "../results/nonlinear_spring_2d/seed-1234_kind-projected_robust/model_best.jld2",
    ),
    "projected";
    single_factorize=false,
)

u0 = initial_conditions(StableRNG(2), Float64, 4)
ts = 0.0f0:0.1f0:1000.0f0

prob = ODEProblem(nonlinear_spring_2d, u0, (first(ts), last(ts)), nothing)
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
    ).u;

vanilla_predictions = model_vanilla((u0, ts)).u;
# 252.491 ms (2210136 allocations: 356.67 MiB)
@btime $model_vanilla(($u0, $ts));

soft_constraints_vanilla_predictions = model_soft_constraints_vanilla((u0, ts)).u;
# 251.268 ms (2210136 allocations: 356.67 MiB)
@btime $model_soft_constraints_vanilla(($u0, $ts));

stabilized_predictions = model_stabilized((u0, ts)).u;
# 639.264 ms (6650585 allocations: 653.32 MiB)
@btime $model_stabilized(($u0, $ts));

stabilized_2_predictions = model_stabilized_2((u0, ts)).u;
# 1.294 s (13279920 allocations: 1.27 GiB)
@btime $model_stabilized_2(($u0, $ts));

projected_robust_predictions = model_projected_robust((u0, ts)).u;
# 681.916 ms (7803635 allocations: 1.22 GiB)
@btime $model_projected_robust(($u0, $ts));

# Plotting and other niceties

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
    for i in axes(predictions, 2)
        color = colors[i]
        lines!(ax, predictions[1, i, :], predictions[2, i, :]; color, linewidth=2)
    end
    return nothing
end

L = length(ts)
L = 1000

begin
    fig = Figure(; size=(500 * 3, 500 * 2))
    colors = cgrad(:seaborn_bright, size(u0, 2); categorical=true)

    all_axes = []

    ax = CairoMakie.Axis(
        fig[1:2, 1]; title="Ground Truth", ylabel=L"q_2", aspect=1, ax_kwargs...
    )
    hidexdecorations!(ax)
    push!(all_axes, ax)
    plot_xy!(ax, gt_predictions[1:L], colors)

    ax = CairoMakie.Axis(
        fig[1:2, 2];
        title="Vanilla Neural ODE", #ylabel=L"q_2",
        aspect=1,
        ax_kwargs...,
    )
    hidedecorations!(ax)
    push!(all_axes, ax)
    plot_xy!(ax, vanilla_predictions[1:L], colors)

    ax = CairoMakie.Axis(
        fig[3:4, 2];
        title="Vanilla Neural ODE\nwith Soft Constraints",
        # ylabel=L"q_2",
        xlabel=L"q_1",
        aspect=1,
        ax_kwargs...,
    )
    hideydecorations!(ax)
    push!(all_axes, ax)
    plot_xy!(ax, soft_constraints_vanilla_predictions[1:L], colors)

    ax = CairoMakie.Axis(
        fig[1:2, 3];
        title="Stabilized Neural ODE",
        # ylabel=L"q_2",
        aspect=1,
        # xlabel=L"q_1",
        ax_kwargs...,
    )
    hidedecorations!(ax)
    push!(all_axes, ax)
    plot_xy!(ax, stabilized_predictions[1:L], colors)

    ax = CairoMakie.Axis(
        fig[3:4, 3];
        title="Stabilized Neural ODE\n(gamma=2.0)",
        # ylabel=L"q_2",
        xlabel=L"q_1",
        aspect=1,
        ax_kwargs...,
    )
    hideydecorations!(ax)
    push!(all_axes, ax)
    plot_xy!(ax, stabilized_2_predictions[1:L], colors)

    # ax = CairoMakie.Axis(
    #     fig[1:2, 4];
    #     title="Projected Neural ODE (Ours)",
    #     ylabel=L"q_2",
    #     # xlabel=L"q_1",
    #     ax_kwargs...,
    # )
    # plot_xy!(ax, projected_predictions, colors)

    ax = CairoMakie.Axis(
        fig[3:4, 1];
        title="Projected Neural ODE\n(Multiple Factorize) (Ours)",
        ylabel=L"q_2",
        xlabel=L"q_1",
        aspect=1,
        ax_kwargs...,
    )
    push!(all_axes, ax)
    plot_xy!(ax, projected_robust_predictions[1:L], colors)

    linkaxes!(all_axes...)

    fig
end

save(
    joinpath(
        @__DIR__, "..", "results", "nonlinear_spring_2d", "ns2d_trajectories_single_row.pdf"
    ),
    fig,
)

# Metrics
function error_norm_slice(x, y)
    return mean(abs, (x .- y) ./ y)
end

errors_vanilla = error_norm_slice.(vanilla_predictions, gt_predictions)
errors_soft_constraints_vanilla =
    error_norm_slice.(
        soft_constraints_vanilla_predictions,
        gt_predictions[1:length(soft_constraints_vanilla_predictions)],
    )
# errors_projected = error_norm_slice.(projected_predictions, gt_predictions)
errors_projected_robust = error_norm_slice.(projected_robust_predictions, gt_predictions)
errors_stabilized = error_norm_slice.(stabilized_predictions, gt_predictions)
errors_stabilized_2 = error_norm_slice.(stabilized_2_predictions, gt_predictions)

constraints_error_vanilla = mean.(abs2, constraints_corrected.(vanilla_predictions, ts))
# constraints_error_projected = mean.(abs2, constraints_corrected.(projected_predictions, ts))
constraints_error_projected_robust =
    mean.(abs2, constraints_corrected.(projected_robust_predictions, ts))
constraints_error_stabilized =
    mean.(abs2, constraints_corrected.(stabilized_predictions, ts))
constraints_error_stabilized_2 =
    mean.(abs2, constraints_corrected.(stabilized_2_predictions, ts))
constraints_error_soft_constraints_vanilla =
    mean.(
        abs2,
        constraints_corrected.(
            soft_constraints_vanilla_predictions,
            ts[1:length(soft_constraints_vanilla_predictions)],
        ),
    )

begin
    fig = Figure(; size=(1000, 500))
    colors = cgrad(:seaborn_bright, 6; categorical=true)
    W = 200

    ax = CairoMakie.Axis(
        fig[1, 1];
        xlabel="Time",
        ylabel="Relative Abs. Error (Log Scale)",
        title="States",
        yscale=log10,
        ax_kwargs...,
    )
    # l3 = lines!(ax, ts, runmean(errors_projected, W); color=colors[1], linewidth=2)
    l1 = lines!(ax, ts, runmean(errors_vanilla, W); color=colors[3], linewidth=2)
    l2 = lines!(ax, ts, runmean(errors_stabilized, W); color=colors[6], linewidth=2)
    l4 = lines!(
        ax, ts, runmean(errors_soft_constraints_vanilla, W); color=colors[4], linewidth=2
    )
    l5 = lines!(ax, ts, runmean(errors_projected_robust, W); color=colors[2], linewidth=2)
    l6 = lines!(ax, ts, runmean(errors_stabilized_2, W); color=colors[5], linewidth=2)
    ylims!(ax, (1e-4, 1e3))

    axislegend(
        ax,
        [l1, l4, l2, l5, l6],
        [
            "Vanilla Neural ODE",
            "Vanilla Neural ODE with Soft Constraints",
            "Stabilized Neural ODE",
            # "Projected Neural ODE (Ours)",
            "Projected Neural ODE (Multiple Factorize) (Ours)",
            "Stabilized Neural ODE (gamma=2.0)",
        ];
        position=:rb,
        alpha=0.8,
        backgroundcolor=:transparent,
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
        color=colors[3],
        linewidth=2,
    )
    l2 = lines!(
        ax,
        ts[2:end],
        runmean(constraints_error_stabilized, W)[2:end];
        color=colors[6],
        linewidth=2,
    )
    # l3 = lines!(
    #     ax,
    #     ts[2:end],
    #     runmean(constraints_error_projected, W)[2:end];
    #     color=colors[1],
    #     linewidth=2,
    # )
    l4 = lines!(
        ax,
        ts[2:length(soft_constraints_vanilla_predictions)],
        runmean(constraints_error_soft_constraints_vanilla, W)[2:end];
        color=colors[4],
        linewidth=2,
    )
    l5 = lines!(
        ax,
        ts[2:end],
        runmean(constraints_error_projected_robust, W)[2:end];
        color=colors[2],
        linewidth=2,
    )
    l6 = lines!(
        ax,
        ts[2:end],
        runmean(constraints_error_stabilized_2, W)[2:end];
        color=colors[5],
        linewidth=2,
    )

    fig
end

save(
    joinpath(
        @__DIR__, "..", "results", "nonlinear_spring_2d", "ns2d_relative_error_plots.pdf"
    ),
    fig,
)

JLD2.jldsave(
    joinpath(@__DIR__, "..", "results", "nonlinear_spring_2d", "plotdata.jld2");
    gt_predictions,
    vanilla_predictions,
    soft_constraints_vanilla_predictions,
    # projected_predictions,
    projected_robust_predictions,
    stabilized_predictions,
    stabilized_2_predictions,
    errors_vanilla,
    errors_soft_constraints_vanilla,
    # errors_projected,
    errors_projected_robust,
    errors_stabilized,
    errors_stabilized_2,
    constraints_error_vanilla,
    constraints_error_soft_constraints_vanilla,
    # constraints_error_projected,
    constraints_error_projected_robust,
    constraints_error_stabilized,
    constraints_error_stabilized_2,
)
