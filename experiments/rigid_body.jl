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

const probname = splitext(basename(@__FILE__))[1]
const fname = Symbol(probname)
const gen_training_data_name = Symbol(:generate_training_data_, probname)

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


model_stabilized10, ps_stabilized10 = main("stabilized"; gamma=10.0f0)

function load_ckpt(path, args...; kwargs...)
    model = main(args...; kwargs..., only_model=true)
    @set! model.node.kwargs = (; model.node.kwargs..., maxiters=100000)
    data = jldopen(path, "r")
    return StatefulLuxLayer{true}(model, data["ps_ckpt"], data["st_ckpt"])
end

model_vanilla = load_ckpt(
    joinpath(@__DIR__, "../results/$(probname)/seed-1234_kind-vanilla/model_best.jld2"),
    "vanilla",
)

model_soft_constraints_vanilla = load_ckpt(
    joinpath(
        @__DIR__,
        "../results/$(probname)/seed-1234_kind-soft_constraints_vanilla/model_best.jld2",
    ),
    "soft_constraints_vanilla",
)

model_stabilized = load_ckpt(
    joinpath(
        @__DIR__,
        "../results/$(probname)/seed-1234_kind-stabilized_gamma-0.05/model_best.jld2",
    ),
    "stabilized",
)

model_stabilized_2 = load_ckpt(
    joinpath(
        @__DIR__,
        "../results/$(probname)/seed-1234_kind-stabilized_gamma-2.0/model_best.jld2",
    ),
    "stabilized";
    gamma=2.0,
)

model_stabilized_10 = load_ckpt(
    joinpath(
        @__DIR__,
        "../results/$(probname)/seed-1234_kind-stabilized_gamma-10.0/model_best.jld2",
    ),
    "stabilized";
    gamma=10.0,
)

model_projected_single_factorize = load_ckpt(
    joinpath(@__DIR__, "../results/$(probname)/seed-1234_kind-projected/model_best.jld2"),
    "projected";
    single_factorize=true,
)

model_projected_robust = load_ckpt(
    joinpath(
        @__DIR__, "../results/$(probname)/seed-1234_kind-projected_robust/model_best.jld2"
    ),
    "projected";
    single_factorize=false,
)

u0 = initial_conditions(StableRNG(2), Float64, 256)
ts = 0.0f0:0.1f0:1000.0f0

prob = ODEProblem(eval(fname), u0, (first(ts), last(ts)), nothing)
constraints_corrected = (u, t) -> constraints(u, t) .- constraints(u0, 0.0)

gt_predictions =
    solve(
        prob,
        Tsit5();
        abstol=1e-6,
        reltol=1e-6,
        callback=SimpleManifoldProjection(
            constraints_corrected; save=false, constraints_jacobian
        ),
        saveat=step(ts),
    ).u;

vanilla_predictions = model_vanilla((u0, ts)).u;
# 244.691 ms (2090130 allocations: 327.37 MiB)
@btime $model_vanilla(($u0, $ts));

soft_constraints_vanilla_predictions = model_soft_constraints_vanilla((u0, ts)).u;
# 241.062 ms (2090130 allocations: 327.37 MiB)
@btime $model_soft_constraints_vanilla(($u0, $ts));

stabilized_predictions = model_stabilized((u0, ts)).u;
# 590.997 ms (3590864 allocations: 425.36 MiB)
@btime $model_stabilized(($u0, $ts));

stabilized_2_predictions = model_stabilized_2((u0, ts)).u;
# 592.811 ms (3590862 allocations: 425.36 MiB)
@btime $model_stabilized_2(($u0, $ts));

stabilized_10_predictions = model_stabilized_10((u0, ts)).u;
# 354.355 ms (3470408 allocations: 414.36 MiB)
@btime $model_stabilized_10(($u0, $ts));

projected_predictions = model_projected_single_factorize((u0, ts)).u;
# 400.512 ms (4420187 allocations: 516.21 MiB)
@btime $model_projected_single_factorize(($u0, $ts));

projected_robust_predictions = model_projected_robust((u0, ts)).u;
# 538.719 ms (5010187 allocations: 616.15 MiB)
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
    # spinewidth=2.5,
    xlabelsize=22,
    ylabelsize=22,
)

function plot_xy!(ax, predictions, colors)
    predictions = stack(predictions)
    for i in 1:min(4, size(predictions, 2))
        color = colors[i]
        lines!(
            ax,
            predictions[1, i, :],
            predictions[2, i, :],
            predictions[3, i, :];
            color,
            linewidth=2,
        )
    end
    return nothing
end

begin
    fig = Figure(; size=(500 * 4, 500 * 2.3))
    colors = cgrad(:tableau_20, min(4, size(u0, 2)); categorical=true)
    all_axes = []

    ax = CairoMakie.Axis3(
        fig[1:2, 1];
        title="Ground Truth",
        ylabel=L"y",
        xlabel=L"x",
        aspect = :equal,
        ax_kwargs...,
    )
    push!(all_axes, ax)
    plot_xy!(ax, gt_predictions, colors)

    ax = CairoMakie.Axis3(
        fig[3:4, 1];
        title="Vanilla Neural ODE",
        ylabel=L"y",
        aspect = :equal,
        ax_kwargs...,
    )
    # hidedecorations!(ax; grid=false)
    push!(all_axes, ax)
    plot_xy!(ax, vanilla_predictions[1:1000], colors)

    ax = CairoMakie.Axis3(
        fig[3:4, 2];
        title="Vanilla Neural ODE\nwith Soft Constraints",
        ylabel=L"y",
        xlabel=L"x",
        aspect = :equal,
        ax_kwargs...,
    )
    push!(all_axes, ax)
    # hideydecorations!(ax; grid=false)
    plot_xy!(ax, soft_constraints_vanilla_predictions, colors)

    ax = CairoMakie.Axis3(
        fig[1:2, 2];
        title="Stabilized Neural ODE",
        ylabel=L"y",
        # xlabel=L"x",
        aspect = :equal,
        ax_kwargs...,
    )
    # hidedecorations!(ax; grid=false)
    push!(all_axes, ax)
    plot_xy!(ax, stabilized_predictions, colors)

    ax = CairoMakie.Axis3(
        fig[1:2, 3];
        title="Stabilized Neural ODE\n(gamma=2.0)",
        ylabel=L"y",
        aspect = :equal,
        xlabel=L"x",
        ax_kwargs...,
    )
    # hideydecorations!(ax; grid=false)
    push!(all_axes, ax)
    plot_xy!(ax, stabilized_2_predictions, colors)

    ax = CairoMakie.Axis3(
        fig[3:4, 3];
        title="Stabilized Neural ODE\n(gamma=10.0)",
        ylabel=L"y",
        aspect = :equal,
        xlabel=L"x",
        ax_kwargs...,
    )
    # hideydecorations!(ax; grid=false)
    push!(all_axes, ax)
    plot_xy!(ax, stabilized_10_predictions, colors)

    ax = CairoMakie.Axis3(
        fig[1:2, 4];
        title="Projected Neural ODE (Ours)",
        ylabel=L"y",
        aspect = :equal,
        # xlabel=L"x",
        ax_kwargs...,
    )
    # hidedecorations!(ax; grid=false)
    push!(all_axes, ax)
    plot_xy!(ax, projected_predictions, colors)

    ax = CairoMakie.Axis3(
        fig[3:4, 4];
        title="Projected Neural ODE\n(Multiple Factorize) (Ours)",
        ylabel=L"y",
        xlabel=L"x",
        aspect = :equal,
        ax_kwargs...,
    )
    # hideydecorations!(ax; grid=false)
    push!(all_axes, ax)
    plot_xy!(ax, projected_robust_predictions, colors)

    # linkaxes!(all_axes...)

    fig
end

save(
    joinpath(@__DIR__, "..", "results", "$(probname)", "rbp_trajectories_single_row.pdf"),
    fig,
)

# Metrics
errors_vanilla = error_norm_slice.(vanilla_predictions, gt_predictions)
errors_soft_constraints_vanilla =
    error_norm_slice.(
        soft_constraints_vanilla_predictions,
        gt_predictions[1:length(soft_constraints_vanilla_predictions)],
    )
errors_projected = error_norm_slice.(projected_predictions, gt_predictions)
errors_projected_robust = error_norm_slice.(projected_robust_predictions, gt_predictions)
errors_stabilized = error_norm_slice.(stabilized_predictions, gt_predictions)
errors_stabilized_2 = error_norm_slice.(stabilized_2_predictions, gt_predictions)
errors_stabilized_10 = error_norm_slice.(stabilized_10_predictions, gt_predictions)

constraints_error_vanilla = mean.(abs2, constraints_corrected.(vanilla_predictions, ts))
constraints_error_projected = mean.(abs2, constraints_corrected.(projected_predictions, ts))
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
constraints_error_stabilized_10 =
    mean.(abs2, constraints_corrected.(stabilized_10_predictions, ts))

# begin
#     fig = Figure(; size=(1000, 500))
#     colors = cgrad(:tableau_20, 6; categorical=true)
#     W = 200

#     ax = CairoMakie.Axis(
#         fig[1, 1];
#         xlabel="Time",
#         ylabel="Relative Abs. Error (Log Scale)",
#         title="States",
#         yscale=log10,
#         ax_kwargs...,
#     )
#     l3 = lines!(ax, ts, runmean(errors_projected, W); color=colors[1], linewidth=2)
#     l1 = lines!(ax, ts, runmean(errors_vanilla, W); color=colors[3], linewidth=2)
#     l2 = lines!(ax, ts, runmean(errors_stabilized, W); color=colors[6], linewidth=2)
#     l4 = lines!(
#         ax, ts, runmean(errors_soft_constraints_vanilla, W); color=colors[4], linewidth=2
#     )
#     l5 = lines!(ax, ts, runmean(errors_projected_robust, W); color=colors[2], linewidth=2)
#     l6 = lines!(ax, ts, runmean(errors_stabilized_2, W); color=colors[5], linewidth=2)
#     ylims!(ax, (1e-3, 1e4))

#     ax = CairoMakie.Axis(
#         fig[1, 2];
#         xlabel="Time",
#         ylabel="Abs. Error (Log Scale)",
#         yscale=log10,
#         title="Constraints",
#         yaxisposition=:right,
#         ax_kwargs...,
#     )
#     ylims!(ax, (1e-10, 5.0))

#     l1 = lines!(
#         ax,
#         ts[2:end],
#         runmean(constraints_error_vanilla, W)[2:end];
#         color=colors[3],
#         linewidth=2,
#     )
#     l2 = lines!(
#         ax,
#         ts[2:end],
#         runmean(constraints_error_stabilized, W)[2:end];
#         color=colors[6],
#         linewidth=2,
#     )
#     l3 = lines!(
#         ax,
#         ts[2:end],
#         runmean(constraints_error_projected, W)[2:end];
#         color=colors[1],
#         linewidth=2,
#     )
#     l4 = lines!(
#         ax,
#         ts[2:length(soft_constraints_vanilla_predictions)],
#         runmean(constraints_error_soft_constraints_vanilla, W)[2:end];
#         color=colors[4],
#         linewidth=2,
#     )
#     l5 = lines!(
#         ax,
#         ts[2:end],
#         runmean(constraints_error_projected_robust, W)[2:end];
#         color=colors[2],
#         linewidth=2,
#     )
#     l6 = lines!(
#         ax,
#         ts[2:end],
#         runmean(constraints_error_stabilized_2, W)[2:end];
#         color=colors[5],
#         linewidth=2,
#     )

#     axislegend(
#         ax,
#         [l1, l4, l2, l3, l5, l6],
#         [
#             "Vanilla Neural ODE",
#             "Vanilla Neural ODE with Soft Constraints",
#             "Stabilized Neural ODE",
#             "Projected Neural ODE (Ours)",
#             "Projected Neural ODE (Multiple Factorize) (Ours)",
#             "Stabilized Neural ODE (gamma=2.0)",
#         ];
#         position=:rb,
#         alpha=0.8,
#         backgroundcolor=:transparent,
#     )

#     fig
# end

# save(joinpath(@__DIR__, "..", "results", "$(probname)", "rbp_relative_error_plots.pdf"), fig)

JLD2.jldsave(
    joinpath(@__DIR__, "..", "results", "$(probname)", "plotdata.jld2");
    gt_predictions,
    vanilla_predictions,
    soft_constraints_vanilla_predictions,
    projected_predictions,
    projected_robust_predictions,
    stabilized_predictions,
    stabilized_2_predictions,
    stabilized_10_predictions,
    errors_vanilla,
    errors_soft_constraints_vanilla,
    errors_projected,
    errors_projected_robust,
    errors_stabilized,
    errors_stabilized_2,
    errors_stabilized_10,
    constraints_error_vanilla,
    constraints_error_soft_constraints_vanilla,
    constraints_error_projected,
    constraints_error_projected_robust,
    constraints_error_stabilized,
    constraints_error_stabilized_2,
    constraints_error_stabilized_10,
)
