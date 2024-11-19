using CairoMakie

@views function plot_trajectory(
    tsteps,
    pred_traj;
    target_points_gt=nothing,
    N=1,
    colorscheme=:seaborn_bright,
    constraints=nothing,
    title="",
    true_trajectory=nothing,
    legend=false,
    train_end=nothing,
    training_data=nothing,
)
    colors = CairoMakie.cgrad(colorscheme, N)

    if training_data !== nothing
        training_tsteps = training_data[1]
        training_data = stack(training_data[2])
    else
        training_tsteps = tsteps
    end

    plot_predictions = training_tsteps !== nothing
    plot_constraints = constraints !== nothing
    plot_true_trajectory = true_trajectory !== nothing

    fig = Figure(;
        size=(
            512 * (1 + plot_true_trajectory + plot_predictions),
            512 * (1 + plot_constraints),
        ),
    )

    ax_1 = CairoMakie.Axis(fig[1, 1]; ylabel=L"u(t)", xlabel=L"t")

    idx, ax_2 = nothing, nothing
    if training_tsteps !== nothing
        train_end === nothing && (train_end = last(training_tsteps))
        idx = searchsortedfirst(tsteps, train_end)
        ax_2 = CairoMakie.Axis(fig[1, 2]; ylabel=L"u(t)", xlabel=L"t", yaxisposition=:right)
    end

    pred_traj = Array(pred_traj(tsteps))

    line_list = []
    label_list = []

    prob_dims = training_data === nothing ? size(pred_traj, 1) : size(training_data, 1)

    for i = 1:min(N, size(pred_traj, 2)), j = 1:prob_dims
        l = CairoMakie.lines!(
            ax_1,
            tsteps,
            pred_traj[j, i, :];
            color=colors[i],
            linewidth=1,
        )
        if training_data !== nothing
            CairoMakie.lines!(
                ax_2,
                tsteps[1:idx],
                pred_traj[j, i, 1:idx];
                color=colors[i],
                linewidth=1,
            )
            CairoMakie.scatter!(
                ax_2,
                training_tsteps,
                training_data[j, i, :];
                color=colors[i],
                markersize=8,
                strokewidth=1,
            )
        end
        if j == 1
            push!(line_list, l)
            push!(label_list, L"(u(t))_{%$i}")
        end
    end

    if train_end !== nothing
        CairoMakie.vlines!(ax_1, train_end; color=:black, linestyle=:dash)
    end

    legend && CairoMakie.axislegend(ax_1, line_list, label_list)

    if true_trajectory !== nothing
        ax_1.title = "Predicted Trajectory"
        ax_3 = CairoMakie.Axis(
            fig[1, 2+(training_tsteps!==nothing)];
            ylabel=L"u(t)",
            xlabel=L"t",
            title="True Trajectory",
        )
        true_trajectory = Array(true_trajectory(tsteps))
        for i = 1:min(N, size(true_trajectory, 2)), j = 1:size(true_trajectory, 1)
            CairoMakie.lines!(ax_3, tsteps, true_trajectory[j, i, :]; color=colors[i])
        end
    end

    if !isempty(title)
        fig[0, :] = CairoMakie.Label(fig, title; font=:bold, fontsize=20, tellwidth=false)
    end

    if constraints !== nothing
        ax_dynamics = ax_1
        ax_dynamics.xlabelvisible = false
        ax_dynamics.xticklabelsvisible = false
        ax_dynamics.xticksvisible = false

        ax_4 = CairoMakie.Axis(fig[2, 1]; xlabel=L"t", ylabel=L"\mathcal{M}(u(t), t)")

        initial_cons = constraints(pred_traj[:, :, 1], tsteps[1])
        cons_sat = constraints.(eachslice(pred_traj; dims=3), tsteps) .- (initial_cons,)

        means = [vec(mean(abs, x; dims=2)) for x in cons_sat]

        for i in eachindex(means[1])
            CairoMakie.lines!(
                ax_4,
                tsteps,
                [x[i] for x in means];
                color=colors[i],
                linewidth=0.5,
            )
        end

        CairoMakie.hlines!(ax_4, 0; color=:black, linestyle=:dash)
        if train_end !== nothing
            CairoMakie.vlines!(ax_4, train_end; color=:black, linestyle=:dash)
        end

        CairoMakie.linkxaxes!(ax_4, ax_dynamics)
    end

    if target_points_gt !== nothing
        ax_5 = CairoMakie.Axis(
            fig[2, 2];
            xlabel=L"t",
            ylabel="MSE Ground Truth",
            yaxisposition=:right,
        )

        diffs = [
            mean(abs2, target_points_gt[i] .- pred_traj[:, :, i]; dims=2) for
            i = 1:size(pred_traj, 3)
        ]

        for i in eachindex(diffs[1])
            CairoMakie.lines!(
                ax_5,
                tsteps,
                [x[i] for x in diffs];
                color=colors[i],
                linewidth=0.5,
            )
        end

        CairoMakie.hlines!(ax_5, 0; color=:black, linestyle=:dash)
        if train_end !== nothing
            CairoMakie.vlines!(ax_5, train_end; color=:black, linestyle=:dash)
        end
    end

    return fig
end
