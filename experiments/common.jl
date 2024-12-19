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
    solver_traindata=nothing,
    solver_full=Rodas5(),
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

    sol = solve(
        prob,
        solver_traindata;
        callback,
        abstol=1e-12,
        reltol=1e-12,
        saveat=Δt,
        tstops=Δt,
    )

    @printf "solving the problem completed!\n"

    @printf "cleaning up the solution\n"

    target_points, target_tsteps = ManifoldNeuralODEs.unique_points(sol; saveat=Δt)
    max_err = maximum(
        Base.Fix1(maximum, abs),
        constraints_corrected.(target_points, target_tsteps),
    )
    @printf "max_err: %g\n" max_err

    max_err > err_tol && error("max_err: $(max_err) is too large...")

    @printf "solving the problem for ground truth (%g, %g)\n" long_tspan[1] long_tspan[2]

    prob = ODEProblem(ode_fn, u0, long_tspan, nothing)
    long_term_sol = solve(
        prob,
        solver_full;
        callback,
        abstol=1e-12,
        reltol=1e-12,
        saveat=0.01,
        progress=true,
    )

    target_points_gt, target_tsteps_gt =
        ManifoldNeuralODEs.unique_points(long_term_sol; saveat=0.01)
    max_err = maximum(
        Base.Fix1(maximum, abs),
        constraints_corrected.(target_points_gt, target_tsteps_gt),
    )
    @printf(
        "max_err of constraints for ground truth (%g, %g): %g\n",
        minimum(target_tsteps_gt),
        maximum(target_tsteps_gt),
        max_err,
    )

    mkpath(dirname(filepath))
    jldsave(filepath; target_points, target_tsteps, target_points_gt, target_tsteps_gt)

    @printf "saved the data to %s!\n" filepath

    return target_points, target_tsteps, target_points_gt, target_tsteps_gt
end

function train_model(
    kind::Symbol,
    (target_points, target_tsteps, target_points_gt, target_tsteps_gt),
    node;
    seed::Int=1234,
    # Optimization
    minibatch_optimizer=Optimisers.Adam(0.001f0),
    minibatch_epochs=100,
    minibatch_scheduler=CosAnneal(
        minibatch_optimizer.eta,
        minibatch_optimizer.eta / 10,
        minibatch_epochs * 25,
    ),
    fullbatch_optimizer=BFGS(;
        linesearch=LineSearches.HagerZhang(),
        initial_stepnorm=0.01f0,
    ),
    fullbatch_maxiters=2000,
    gamma=0.05f0,
    initial_ps=nothing,
    # Dataloader options
    time_length_each::Int=16,
    tjump::Int=2,
    # Plotting/Visualization
    print_every=100,
    ckpt_every=100,
    max_checkpoints=5,
    plot_every=500,
    expt_dir,
    constraints=nothing,
)
    rng = Random.default_rng()
    Random.seed!(rng, seed)

    dir_name = "seed-$(seed)_kind-$(kind)"
    kind == :stabilized && (dir_name *= "_gamma-$(gamma)")
    expt_dir = joinpath(expt_dir, dir_name)
    mkpath(expt_dir)
    @printf "Experiment directory: %s\n" expt_dir

    progress_table = ProgressTableWithCSVLogging(;
        log_dir=expt_dir,
        header=[
            "Mode",
            "Iteration",
            "Loss",
            "μ(Loss)",
            "σ(Loss)",
            "η",
            "μ(η)",
            "σ(η)",
            "N.F.E.",
            "μ(N.F.E.)",
            "σ(N.F.E.)",
            "Time (s/iter)",
            "μ(Time)",
            "σ(Time)",
            "Data Loss",
            "Constraints Loss",
        ],
        widths=[30, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 25, 25],
        format=[
            "%s",
            "%8d",
            "%.9f",
            "%.9f",
            "%.9f",
            "%.9f",
            "%.9f",
            "%.9f",
            "%4.5f",
            "%4.5f",
            "%4.5f",
            "%.9f",
            "%.9f",
            "%.9f",
            "%.9f",
            "%.9f",
        ],
        color=[
            :normal,
            :normal,
            :blue,
            :blue,
            :blue,
            :normal,
            :normal,
            :normal,
            :blue,
            :blue,
            :blue,
            :red,
            :red,
            :red,
            :green,
            :green,
        ],
        border=true,
        alignment=[
            :left,
            :center,
            :center,
            :center,
            :center,
            :center,
            :center,
            :center,
            :center,
            :center,
            :center,
            :center,
            :center,
            :center,
            :center,
            :center,
        ],
    )

    target_points = map(Broadcast.BroadcastFunction(Float32), target_points)
    target_tsteps = Float32.(target_tsteps)

    u0_data, ts_data, target_data = ManifoldNeuralODEs.split_data_into_overlapping_batches(
        target_points,
        target_tsteps,
        time_length_each,
        tjump,
    )
    device_iterator = DeviceIterator(cpu_device(), zip(u0_data, ts_data, target_data))

    model_testing = ArbitraryTimeNeuralODE(node)

    @set! node.kwargs = (node.kwargs..., maxiters=250)
    model = ArbitraryTimeNeuralODE(node)

    ps, st = Lux.setup(rng, model)
    ps = ComponentArray(ps)
    ps_axes = ComponentArrays.getaxes(ps)
    psT = eltype(ps)

    smodel = StatefulLuxLayer{true}(model, nothing, st)

    function constraints_loss(pred, ts)
        init_g = constraints(pred.u[1], ts[1])
        return mapreduce(+, enumerate(pred.u)) do (i, u)
            sum(abs2, constraints(u, ts[i]) .- init_g)
        end / length(pred.u)
    end
    function data_loss(pred, targets)
        return ManifoldNeuralODEs.compute_mse_loss(
            pred.u,
            targets;
            extra_weight_on_last=10.0f0,
        )
    end

    constraints_in_loss = startswith(string(kind), "soft_constraints")
    kind = constraints_in_loss ? Symbol(string(kind)[18:end]) : kind

    loss_function = if constraints_in_loss
        (θ, (u0s, ts, targets)) -> begin
            θ = to_carray(θ, psT, ps_axes)
            pred = smodel((u0s, ts), θ)
            return data_loss(pred, targets) + constraints_loss(pred, ts)
        end
    else
        (θ, (u0s, ts, targets)) -> begin
            θ = to_carray(θ, psT, ps_axes)
            return data_loss(smodel((u0s, ts), θ), targets)
        end
    end

    loss_initial = loss_function(ps, (target_points[1], target_tsteps, target_points))
    @printf "Initial Loss: %.9f\n" loss_initial

    long_tsteps = Float32.(target_tsteps_gt)

    # Minibatch Training
    @printf "Starting Minibatch Training...\n"
    print_header(progress_table)

    running_loss = OnlineStats.CircBuff(eltype(loss_initial), print_every; rev=true)
    lr_buff = OnlineStats.CircBuff(eltype(loss_initial), print_every; rev=true)
    running_time = OnlineStats.CircBuff(Float64, print_every; rev=true)
    running_nfe = OnlineStats.CircBuff(Float64, print_every; rev=true)

    cur_time = time()

    all_ckpts = []
    best_loss = loss_initial

    checkpoint_callback =
        (opt_state, loss) -> begin
            if mod1(opt_state.iter, ckpt_every) == 1
                ps_ckpt = opt_state.u
                st_ckpt = smodel.st

                current_model_path = joinpath(expt_dir, "model_$(opt_state.iter).jld2")
                @save current_model_path ps_ckpt st_ckpt

                push!(all_ckpts, current_model_path)
                while (length(all_ckpts) > max_checkpoints)
                    rm(popfirst!(all_ckpts); force=true)
                end

                if loss < best_loss
                    best_loss = loss
                    best_model_path = joinpath(expt_dir, "model_best.jld2")
                    @save best_model_path ps_ckpt st_ckpt
                end
            end
        end

    force_plot = false
    plotting_callback =
        (opt_state, loss) -> begin
            if (mod1(opt_state.iter, plot_every) == 1 && opt_state.iter > 100) || force_plot
                θ = to_carray(opt_state.u, psT, ps_axes)
                pred_traj = first(
                    model_testing((target_points[1], long_tsteps), θ, Lux.testmode(st)),
                )
                fig = plot_trajectory(
                    long_tsteps,
                    pred_traj;
                    target_points_gt=target_points_gt,
                    N=4,
                    colorscheme=:seaborn_bright,
                    constraints,
                    title="kind: $(kind), seed: $(seed), loss: $(loss), iter: $(opt_state.iter)",
                    train_end=last(target_tsteps),
                    training_data=(target_tsteps, target_points),
                )

                isdefined(Main, :VSCodeServer) && display(fig)

                filename = joinpath(expt_dir, "plot_$(opt_state.iter).pdf")
                save(filename, fig)
            end
        end

    get_validation_losses =
        (opt_state,) -> begin
            θ = to_carray(opt_state.u, psT, ps_axes)
            pred_traj = first(
                model_testing((target_points[1], long_tsteps), θ, Lux.testmode(st)),
            )
            pred = pred_traj(long_tsteps)
            closs = constraints_loss(pred, long_tsteps)
            dloss = ManifoldNeuralODEs.compute_mse_loss(pred.u, target_points_gt)
            dloss ≥ 1e4 && (dloss = Inf)
            closs ≥ 1e4 && (closs = Inf)
            return dloss, closs
        end

    simple_callback =
        (opt_state, loss) -> begin
            elapsed_time = time() - cur_time
            fit!(running_time, elapsed_time)

            if minibatch_scheduler !== nothing && hasfield(typeof(opt_state), :original)
                eta = minibatch_scheduler(opt_state.iter)
                Optimisers.adjust!(opt_state.original, eta)
            else
                eta = minibatch_optimizer.eta
            end

            fit!(running_loss, loss)
            fit!(lr_buff, eltype(loss)(eta))

            nfe = Float64(smodel.st.stats.val.nf)
            fit!(running_nfe, nfe)

            if mod1(opt_state.iter, print_every) == 1
                nfe_mean = get_sensible_estimator(mean, running_nfe)
                nfe_std = get_sensible_estimator(std, running_nfe)

                loss_mean = get_sensible_estimator(mean, running_loss)
                loss_std = get_sensible_estimator(std, running_loss)

                eta_mean = get_sensible_estimator(mean, lr_buff)
                eta_std = get_sensible_estimator(std, lr_buff)

                time_mean = get_sensible_estimator(mean, running_time)
                time_std = get_sensible_estimator(std, running_time)

                dloss, closs =
                    opt_state.iter > 1000 ? get_validation_losses(opt_state) : (Inf, Inf)

                add_data_row(
                    progress_table,
                    [
                        "Minibatch Training",
                        opt_state.iter,
                        loss,
                        loss_mean,
                        loss_std,
                        eta,
                        eta_mean,
                        eta_std,
                        nfe,
                        nfe_mean,
                        nfe_std,
                        elapsed_time,
                        time_mean,
                        time_std,
                        dloss,
                        closs,
                    ],
                )
            end

            plotting_callback(opt_state, get_sensible_estimator(mean, running_loss))
            checkpoint_callback(opt_state, get_sensible_estimator(mean, running_loss))

            cur_time = time()
            return false
        end

    opt_func = OptimizationFunction(loss_function, AutoZygote())
    opt_prob = OptimizationProblem(opt_func, ps, device_iterator)
    phase = "minibatch"

    res_minibatch = solve(
        opt_prob,
        minibatch_optimizer;
        epochs=minibatch_epochs,
        callback=simple_callback,
    )

    final_loss =
        loss_function(res_minibatch.u, (target_points[1], target_tsteps, target_points))
    simple_callback((; u=res_minibatch.u, iter=-1), final_loss)

    dloss, closs = get_validation_losses((; u=res_minibatch.u, iter=-1))

    add_data_row(
        progress_table,
        [
            "Minibatch Training",
            -1,
            -1,
            0.0,
            0.0,
            -1,
            -1,
            -1,
            -1,
            -1,
            -1,
            -1,
            -1,
            -1,
            dloss,
            closs,
        ],
    )
    terminate_run(progress_table)

    # Fullbatch Training
    running_loss = OnlineStats.CircBuff(eltype(loss_initial), print_every; rev=true)
    running_time = OnlineStats.CircBuff(Float64, print_every; rev=true)
    cur_time = time()
    phase = "I"

    simple_callback =
        (opt_state, loss) -> begin
            elapsed_time = time() - cur_time
            fit!(running_time, elapsed_time)
            fit!(running_loss, loss)

            nfe = Float64(smodel.st.stats.val.nf)
            fit!(running_nfe, nfe)

            if mod1(opt_state.iter, print_every) == 1
                nfe_mean = get_sensible_estimator(mean, running_nfe)
                nfe_std = get_sensible_estimator(std, running_nfe)

                loss_mean = get_sensible_estimator(mean, running_loss)
                loss_std = get_sensible_estimator(std, running_loss)

                time_mean = get_sensible_estimator(mean, running_time)
                time_std = get_sensible_estimator(std, running_time)

                dloss, closs = get_validation_losses(opt_state)

                add_data_row(
                    progress_table,
                    [
                        "Fullbatch Training $(phase)",
                        opt_state.iter,
                        loss,
                        loss_mean,
                        loss_std,
                        -1,
                        -1,
                        -1,
                        nfe,
                        nfe_mean,
                        nfe_std,
                        elapsed_time,
                        time_mean,
                        time_std,
                        dloss,
                        closs,
                    ],
                )
            end

            plotting_callback(opt_state, get_sensible_estimator(mean, running_loss))
            checkpoint_callback(opt_state, get_sensible_estimator(mean, running_loss))

            cur_time = time()
            return false
        end

    # Fullbatch Training Phase I
    @printf "Starting Fullbatch Training Phase I...\n"
    print_header(progress_table)

    opt_prob = OptimizationProblem(
        opt_func,
        res_minibatch.u,
        (target_points[1], target_tsteps, target_points),
    )
    res_fullbatch = solve(
        opt_prob,
        minibatch_optimizer;
        epochs=fullbatch_maxiters * 10,
        callback=simple_callback,
    )

    loss_after_fullbatch1 =
        loss_function(res_fullbatch.u, (target_points[1], target_tsteps, target_points))
    force_plot = true
    plotting_callback((u=res_fullbatch.u, iter=-1), loss_after_fullbatch1)
    force_plot = false

    dloss, closs = get_validation_losses((; u=res_fullbatch.u, iter=-1))

    add_data_row(
        progress_table,
        [
            "Fullbatch Training I",
            -1,
            loss_after_fullbatch1,
            0.0,
            0.0,
            -1,
            -1,
            -1,
            -1,
            -1,
            -1,
            -1,
            -1,
            -1,
            dloss,
            closs,
        ],
    )
    terminate_run(progress_table)

    # Fullbatch Training Phase II
    @printf "Starting Fullbatch Training Phase II...\n"
    phase = "II"
    print_every = 5
    print_header(progress_table)
    print_every = 5

    opt_prob = OptimizationProblem(
        opt_func,
        res_fullbatch.u,
        (target_points[1], target_tsteps, target_points),
    )

    if fullbatch_optimizer isa StochasticLBFGS && fullbatch_optimizer.f === identity
        @set! fullbatch_optimizer.f =
            Base.Fix2(loss_function, (target_points[1], target_tsteps, target_points))
    end

    try
        res_fullbatch = solve(
            opt_prob,
            fullbatch_optimizer;
            maxiters=fullbatch_maxiters,
            callback=simple_callback,
        )
    catch
        res_fullbatch = solve(
            opt_prob,
            fullbatch_optimizer;
            maxiters=fullbatch_maxiters ÷ 2,
            callback=simple_callback,
        )
    finally
        res_fullbatch = solve(
            opt_prob,
            fullbatch_optimizer;
            maxiters=fullbatch_maxiters ÷ 20,
            callback=simple_callback,
        )
    end

    final_loss =
        loss_function(res_fullbatch.u, (target_points[1], target_tsteps, target_points))

    simple_callback((; u=res_fullbatch.u, iter=-1), final_loss)

    dloss, closs = get_validation_losses((; u=res_fullbatch.u, iter=-1))

    add_data_row(
        progress_table,
        [
            "Fullbatch Training II",
            -1,
            final_loss,
            0.0,
            0.0,
            -1,
            -1,
            -1,
            -1,
            -1,
            -1,
            -1,
            -1,
            -1,
            dloss,
            closs,
        ],
    )
    terminate_run(progress_table, true)

    force_plot = true
    plotting_callback((u=res_fullbatch.u, iter=-1), final_loss)

    θ = to_carray(res_fullbatch.u, psT, ps_axes)
    return θ
end
