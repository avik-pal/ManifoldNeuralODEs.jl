using CairoMakie, JLD2, RollingFunctions

for val in (
    :nonlinear_spring_2d,
    :lotka_volterra,
    :mass_spring,
    :two_body_problem,
    :robot_arm,
    :rigid_body,
)
    var_name = Symbol(val, :_data)
    path = joinpath(@__DIR__, "../../results/$(string(val))/plotdata.jld2")
    @eval begin
        $(var_name) = JLD2.jldopen($(path))
    end
end

all_constraints_keys = [
    "constraints_error_vanilla",
    "constraints_error_soft_constraints_vanilla",
    "constraints_error_stabilized",
    "constraints_error_stabilized_2",
    "constraints_error_stabilized_10",
    "constraints_error_projected",
    "constraints_error_projected_robust",
]

all_error_keys = [
    "errors_vanilla",
    "errors_soft_constraints_vanilla",
    "errors_stabilized",
    "errors_stabilized_2",
    "errors_stabilized_10",
    "errors_projected",
    "errors_projected_robust",
]

model_keys = [
    "Vanilla\nNODE",
    "NODE with\nSoft Constraints",
    "Stabilized\nNODE",
    "Stabilized\nNODE (γ = 2)",
    "Stabilized\nNODE (γ = 10)",
    "Projected\nNODE",
    "Projected NODE\n(Multi Factorize)",
]

function plot_states_error(layout, data, colors)
    ax = CairoMakie.Axis(layout[1, 1]; yscale=log10, aspect=1, spinewidth=3)
    for (key, color) in zip(all_error_keys, colors)
        if haskey(data, key)
            value = data[key]
            ts = (0:(length(value) - 1)) .* 0.1
            lines!(ax, ts, runmean(value, 250); color, linewidth=2)
        end
    end
    return ax
end

function plot_constraints_error(layout, data, colors)
    ax = CairoMakie.Axis(
        layout[1, 2]; yscale=log10, aspect=1, spinewidth=3, yaxisposition=:right
    )
    for (key, color) in zip(all_constraints_keys, colors)
        if haskey(data, key)
            value = data[key][2:end]
            ts = (1:length(value)) .* 0.1
            lines!(ax, ts, runmean(value, 50); color, linewidth=2)
        end
    end
    return ax
end

begin
    fig = Figure(; size=(300 * 3.5, 300 * 3 + 60))
    colors = cgrad(:tableau_20, 7; categorical=true)

    # Lotka Volterra
    g_lv = fig[1, 1] = GridLayout()
    ax = plot_states_error(g_lv, lotka_volterra_data, colors)
    ylims!(ax, (1e-4, 5.0))
    plot_constraints_error(g_lv, lotka_volterra_data, colors)

    # Mass Spring
    g_ms = fig[1, 2] = GridLayout()
    ax = plot_states_error(g_ms, mass_spring_data, colors)
    ylims!(ax, 1e-2, 1e1)
    ax = plot_constraints_error(g_ms, mass_spring_data, colors)
    ylims!(ax, 1e-16, 1.0)

    # Two Body Problem
    g_tbp = fig[2, 1] = GridLayout()
    ax = plot_states_error(g_tbp, two_body_problem_data, colors)
    ylims!(ax, 1e-4, 10.0)
    plot_constraints_error(g_tbp, two_body_problem_data, colors)

    # Nonlinear spring 2D
    g_ns2d = fig[2, 2] = GridLayout()
    ax = plot_states_error(g_ns2d, nonlinear_spring_2d_data, colors)
    ylims!(ax, 1e-3, 1e3)
    plot_constraints_error(g_ns2d, nonlinear_spring_2d_data, colors)

    # Robot Arm
    g_ra = fig[3, 1] = GridLayout()
    ax = plot_states_error(g_ra, robot_arm_data, colors)
    ylims!(ax, 1e-5, 10.0)
    plot_constraints_error(g_ra, robot_arm_data, colors)

    # Rigid Body Problem
    g_rbp = fig[3, 2] = GridLayout()
    ax = ax = plot_states_error(g_rbp, rigid_body_data, colors)
    ylims!(ax, 1e-3, 1e3)
    ax = plot_constraints_error(g_rbp, rigid_body_data, colors)
    ylims!(ax, 1e-11, 1e1)

    # Labels
    for (layout, label, marker) in zip(
        [g_lv, g_ms, g_tbp, g_ns2d, g_ra, g_rbp],
        [
            "Lotka Volterra",
            "Mass Spring System",
            "Two Body Problem",
            "Nonlinear 2D Spring",
            "Robot Arm",
            "Rigid Body Problem",
        ],
        ["A", "B", "C", "D", "E", "F"],
    )
        colgap!(layout, 10)
        Label(
            layout[1, 1, TopLeft()],
            "($(marker))";
            fontsize=26,
            font=:bold,
            padding=(0, 5, 15, 0),
            halign=:right,
        )
        Label(
            layout[1, 1:2, Top()],
            label;
            valign=:bottom,
            font=:bold,
            fontsize=18,
            padding=(0, 0, 15, 0),
        )
    end

    # Legend
    Legend(
        fig[4, :],
        [LineElement(; color, linewidth=3) for color in colors],
        model_keys,
        "Neural ODE Variants";
        # tellheight=false,
        # tellwidth=true,
        framevisible=true,
        framewidth=2.5,
        # rowgap=13,
        orientation=:horizontal,
    )

    # Label the axes
    lab = Label(
        fig[:, 1, Left()],
        L"\textbf{Error (log10 scale)}$\mathbf{\longrightarrow}$";
        fontsize=18,
        font=:bold,
        tellheight=true,
        tellwidth=true,
        padding=(0, 50, 200, 0),
        halign=:center,
        rotation=pi / 2,
    )

    lab = Label(
        g_ra[1, 1, Bottom()],
        "Rel. State Error";
        fontsize=18,
        tellheight=true,
        tellwidth=true,
        padding=(0, 0, 0, 35),
        halign=:center,
    )
    lab = Label(
        g_ra[1, 2, Bottom()],
        "Abs. Constraints\nError";
        fontsize=18,
        tellheight=true,
        tellwidth=true,
        padding=(0, 0, 0, 35),
        halign=:center,
    )

    lab = Label(
        g_rbp[1, 1, Bottom()],
        "Rel. State Error";
        fontsize=18,
        tellheight=true,
        tellwidth=true,
        padding=(0, 0, 0, 35),
        halign=:center,
    )
    lab = Label(
        g_rbp[1, 2, Bottom()],
        "Abs. Constraints\nError";
        fontsize=18,
        tellheight=true,
        tellwidth=true,
        padding=(0, 0, 0, 35),
        halign=:center,
    )

    lab = Label(
        fig[3, :, Bottom()],
        L"\textbf{Time (s) }$\mathbf{\longrightarrow}$";
        fontsize=18,
        font=:bold,
        tellheight=true,
        tellwidth=true,
        padding=(0, 0, 0, 75),
        halign=:center,
    )

    fig
end

save(joinpath(@__DIR__, "../../results/combined_error_plots.pdf"), fig)

function to_scientific_parts(num::Float64)
    iszero(num) && return "0.0000 \\times 10^{0}"
    exponent = floor(Int, log10(abs(num)))
    mantissa = round(num / 10.0^exponent, digits=4)
    return "$(rpad(mantissa, 6, '0')) \\times 10^{$(exponent)}"
end

for val in (
    :nonlinear_spring_2d,
    :lotka_volterra,
    :mass_spring,
    :two_body_problem,
    :robot_arm,
    :rigid_body,
)
    var_name = Symbol(val, :_data)
    data = eval(var_name)
    println(var_name)

    println("\tConstraints Error:")
    for (model, key) in zip(model_keys, all_constraints_keys)
        if haskey(data, key)
            model = join(split(model, "\n"), " ")
            value = data[key]
            println("\t\t", model, ": ", to_scientific_parts(mean(value[2:end])))
        end
    end

    println("\tStates Error:")
    for (model, key) in zip(model_keys, all_error_keys)
        if haskey(data, key)
            model = join(split(model, "\n"), " ")
            value = data[key]
            println("\t\t", model, ": ", to_scientific_parts(mean(value[2:end])))
        end
    end

    println()
end

for val in (
    :nonlinear_spring_2d,
    :lotka_volterra,
    :mass_spring,
    :two_body_problem,
    :robot_arm,
    :rigid_body,
)
    var_name = Symbol(val, :_data)
    data = eval(var_name)
    close(data)
end
