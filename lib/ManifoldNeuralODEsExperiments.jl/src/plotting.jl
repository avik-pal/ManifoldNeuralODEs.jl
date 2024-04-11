@views function plot_trajectory(
        tsteps, pred_traj, title; N=1, colorscheme=:seaborn_bright, true_trajectory=nothing,
        legend=false, train_end=nothing, training_data=nothing, constraints=nothing)
    colors = CairoMakie.cgrad(colorscheme, N; categorical=true)
    if training_data !== nothing
        training_tsteps = training_data[2]
        training_data = stack(training_data[1])
    end
    fig = Figure(;
        size=(516 * (1 + (true_trajectory !== nothing) + (training_tsteps !== nothing)),
            516 * (1 + (constraints === nothing))))
    ax = CairoMakie.Axis(fig[1, 1]; ylabel=L"u(t)", xlabel=L"t")

    idx, ax2 = nothing, nothing
    if training_tsteps !== nothing
        train_end === nothing && (train_end = last(training_tsteps))
        idx = searchsortedfirst(tsteps, train_end)
        ax2 = CairoMakie.Axis(fig[1, 2]; ylabel=L"u(t)", xlabel=L"t", yaxisposition=:right)
    end

    pred_traj = Array(pred_traj(tsteps))
    line_list = []
    label_list = []
    for i in 1:min(N, size(pred_traj, 2)), j in 1:size(pred_traj, 1)
        l = CairoMakie.lines!(ax, tsteps, pred_traj[j, i, :]; color=colors[i], linewidth=1)
        if training_data !== nothing
            # sc = CairoMakie.scatter!(ax, training_tsteps, training_data[j, i, :];
            #     color=colors[i], markersize=8, strokewidth=2)
            # if i == 1 && j == 1
            #     push!(line_list, sc)
            #     push!(label_list, L"Training Data")
            # end

            CairoMakie.lines!(
                ax2, tsteps[1:idx], pred_traj[j, i, 1:idx]; color=colors[i], linewidth=1)
            CairoMakie.scatter!(ax2, training_tsteps, training_data[j, i, :];
                color=colors[i], markersize=8, strokewidth=2)
        end
        if j == 1
            push!(line_list, l)
            push!(label_list, L"(u(t))_{%$i}")
        end
    end

    if train_end !== nothing
        CairoMakie.vlines!(ax, train_end; color=:black, linestyle=:dash)
    end

    legend && CairoMakie.axislegend(ax, line_list, label_list)

    if true_trajectory !== nothing
        ax.title = "Predicted Trajectory"
        ax = CairoMakie.Axis(
            fig[1, 2 + (training_tsteps !== nothing)]; ylabel=L"u(t)", xlabel=L"t")
        true_trajectory = Array(true_trajectory(tsteps))
        for i in 1:min(N, size(true_trajectory, 2)), j in 1:size(true_trajectory, 1)
            CairoMakie.lines!(ax, tsteps, true_trajectory[j, i, :]; color=colors[i])
        end
        ax.title = "True Trajectory"
    end

    fig[0, :] = CairoMakie.Label(fig, title; font=:bold, fontsize=20, tellwidth=false)

    if constraints !== nothing
        ax_dynamics = ax
        ax_dynamics.xlabelvisible = false
        ax_dynamics.xticklabelsvisible = false
        ax_dynamics.xticksvisible = false

        ax = CairoMakie.Axis(fig[2, 1]; xlabel=L"t", ylabel=L"\mathcal{M}(u(t), t)")

        initial_cons = constraints(pred_traj[:, :, 1], tsteps[1])
        cons_sat = constraints.(eachslice(pred_traj; dims=3), tsteps) .- (initial_cons,)

        means = [vec(mean(x; dims=2)) for x in cons_sat]
        vars = [vec(var(x; dims=2)) for x in cons_sat]

        mean_window_mean = [similar(m) for m in means]
        for j in eachindex(means[1]), i in eachindex(means)
            mean_window_mean[i][j] = mean([xx[j] for xx in means[max(1, i - 2500):i]])
        end

        for i in eachindex(means[1])
            mi = [x[i] for x in means]
            mmi = [x[i] for x in mean_window_mean]
            vi = [x[i] for x in vars]
            CairoMakie.lines!(ax, tsteps, mi; color=colors[i], linewidth=2)
            CairoMakie.lines!(
                ax, tsteps, mmi; color=colors[i], linestyle=:dash, linewidth=2)
            CairoMakie.band!(ax, tsteps, mi .- vi, mi .+ vi; color=colors[i])
        end

        CairoMakie.hlines!(ax, 0; color=:black, linestyle=:dash)
        if train_end !== nothing
            CairoMakie.vlines!(ax, train_end; color=:black, linestyle=:dash)
        end

        CairoMakie.linkxaxes!(ax, ax_dynamics)

        if idx !== nothing
            ax2.xlabelvisible = false
            ax2.xticklabelsvisible = false
            ax2.xticksvisible = false

            ax = CairoMakie.Axis(fig[2, 2]; xlabel=L"t",
                ylabel=L"\mathcal{M}(u(t), t)", yaxisposition=:right)

            for i in eachindex(means[1])
                mi = [x[i] for x in means[1:idx]]
                mmi = [x[i] for x in mean_window_mean[1:idx]]
                vi = [x[i] for x in vars[1:idx]]
                CairoMakie.lines!(ax, tsteps[1:idx], mi; color=colors[i], linewidth=2)
                CairoMakie.lines!(
                    ax, tsteps[1:idx], mmi; color=colors[i], linestyle=:dash, linewidth=2)
                CairoMakie.band!(ax, tsteps[1:idx], mi .- vi, mi .+ vi; color=colors[i])
            end

            CairoMakie.hlines!(ax, 0; color=:black, linestyle=:dash)
            if train_end !== nothing
                CairoMakie.vlines!(ax, train_end; color=:black, linestyle=:dash)
            end

            CairoMakie.linkxaxes!(ax, ax2)
        end
    end

    return fig
end
