using OnlineStats,
    ProgressTables, CSV, DataFrames, Printf, ComponentArrays, ManifoldNeuralODEs

function get_sensible_estimator(f::F, os) where {F}
    val = f(OnlineStats.value(os))
    isnan(val) && return 0.0
    return val
end

struct ProgressTableWithCSVLogging
    progress_table::ProgressTable
    csv_file::String
    dataframe::DataFrame
end

function ProgressTableWithCSVLogging(; header, log_dir::String, kwargs...)
    progress_table = ProgressTable(; header, kwargs...)
    csv_file = joinpath(log_dir, "results.csv")
    dataframe = DataFrame(Dict(h => [] for h in header))
    return ProgressTableWithCSVLogging(progress_table, csv_file, dataframe)
end

function print_header(progress_table::ProgressTableWithCSVLogging)
    initialize(progress_table.progress_table)
end

function add_data_row(progress_table::ProgressTableWithCSVLogging, row)
    next(progress_table.progress_table, row)
    flush(stdout)
    push!(progress_table.dataframe, row)
end

function terminate_run(progress_table::ProgressTableWithCSVLogging, write_csv=false)
    finalize(progress_table.progress_table)
    if write_csv
        @printf "Writing results to %s\n" progress_table.csv_file
        CSV.write(progress_table.csv_file, progress_table.dataframe)
    end
end

to_carray(ps::ComponentArray{T}, ::Type{T}, axes) where {T} = ps
to_carray(ps::ComponentArray, ::Type{T}, axes) where {T} = T.(ps)
to_carray(ps::AbstractArray, T::Type, axes) = to_carray(ComponentArray(ps, axes), T, axes)

function generate_training_data(
    pname::String;
    N::Int=64,
    T::Type{<:AbstractFloat}=Float64,
    constraints,
    ode_fn,
    initial_conditions,
    get_training_tspan,
    constraints_jacobian,
    long_tspan,
    err_tol=1e-9,
)
    @printf "setting up the %s dataset\n" pname

    filepath = joinpath(@__DIR__, "../data", "$(pname)_$(N)_$(T).jld2")
    if isfile(filepath)
        try
            @printf "found stored data, loading it!\n"
            target_points = load(filepath, "target_points")
            target_tsteps = load(filepath, "target_tsteps")
            target_points_gt = load(filepath, "target_points_gt")
            target_tsteps_gt = load(filepath, "target_tsteps_gt")

            u0 = target_points[1]
            init_g = constraints(u0, nothing)
            constraints_corrected = (u, t) -> constraints(u, t) .- init_g
            max_err = maximum(
                Base.Fix1(maximum, abs),
                constraints_corrected.(target_points, target_tsteps),
            )
            @printf "max_err: %g\n" max_err

            if max_err > err_tol
                @printf "max_err: %g is too large, regenerating the data!\n" max_err
                rm(filepath)
            else
                return target_points, target_tsteps, target_points_gt, target_tsteps_gt
            end
        catch err
            @printf "error while loading data: %s\n\n" err
            rm(filepath)
        end
    end

    @printf "dataset not found, generating it!\n"

    u0 = initial_conditions(StableRNG(1234), T, N)
    Δt = 0.1

    tspan = get_training_tspan(u0)

    @printf "tspan: (%g, %g)\n" tspan[1] tspan[2]

    init_g = constraints(u0, nothing)
    constraints_corrected = (u, t) -> constraints(u, t) .- init_g
    callback = ManifoldProjection(
        constraints_corrected;
        save=true,
        manifold_jacobian=constraints_jacobian,
        single_factorize=false,
    )

    prob = ODEProblem(ode_fn, u0, tspan, nothing)

    @printf "solving the problem\n"

    sol = solve(prob; callback, abstol=1e-12, reltol=1e-12, saveat=Δt, tstops=Δt)

    @printf "solving the problem completed!\n"

    @printf "cleaning up the solution\n"

    target_points, target_tsteps = ManifoldNeuralODEs.unique_points(sol; saveat=Δt)
    max_err = maximum(
        Base.Fix1(maximum, abs),
        constraints_corrected.(target_points, target_tsteps),
    )
    @printf "max_err: %g\n" max_err

    max_err > err_tol && error("max_err: $(max_err) is too large...")

    prob = ODEProblem(ode_fn, u0, long_tspan, nothing)
    long_term_sol = solve(prob, Rodas5(); callback, abstol=1e-12, reltol=1e-12, saveat=0.01)

    @printf "solving the problem for ground truth (%g, %g)\n" long_tspan[1] long_tspan[2]

    target_points_gt, target_tsteps_gt =
        ManifoldNeuralODEs.unique_points(long_term_sol; saveat=0.01)
    max_err = maximum(
        Base.Fix1(maximum, abs),
        constraints_corrected.(target_points_gt, target_tsteps_gt),
    )
    @printf(
        "max_err of constraints for ground truth (%g, %g): %g\n",
        max_err,
        minimum(target_tsteps_gt),
        maximum(target_tsteps_gt)
    )

    mkpath(dirname(filepath))
    jldsave(filepath; target_points, target_tsteps, target_points_gt, target_tsteps_gt)

    @printf "saved the data to %s!\n" filepath

    return target_points, target_tsteps, target_points_gt, target_tsteps_gt
end
