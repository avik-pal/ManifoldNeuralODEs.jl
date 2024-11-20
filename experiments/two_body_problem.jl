begin
    import Pkg
    Pkg.activate(@__DIR__)
    Pkg.instantiate()
    path = joinpath(@__DIR__, "..")
    path ∈ LOAD_PATH || push!(LOAD_PATH, path)
    @info "Current Environment Stack:" LOAD_PATH
end

using ManifoldNeuralODEs,
    OrdinaryDiffEq,
    LinearAlgebra,
    Random,
    StableRNGs,
    Boltz,
    ComponentArrays,
    ArrayInterface
using Optimization,
    OptimizationOptimJL,
    OptimizationOptimisers,
    LineSearches,
    ParameterSchedulers,
    LineSearches
using OnlineStats, Printf, Statistics, ProgressTables, Setfield
using JLD2

using Comonicon: @main

@isdefined(includet) ? includet("plotting.jl") : include("plotting.jl")
@isdefined(includet) ? includet("common.jl") : include("common.jl")

to_carray(ps::ComponentArray{T}, ::Type{T}, axes) where {T} = ps
to_carray(ps::ComponentArray, ::Type{T}, axes) where {T} = T.(ps)
to_carray(ps::AbstractArray, T::Type, axes) = to_carray(ComponentArray(ps, axes), T, axes)

function initial_conditions(rng::AbstractRNG, ::Type{T}, N::Int) where {T}
    e = (1 // 2) .+ (rand(rng, T, N) ./ 5) # eccentricity drawn from [0.5, 0.7]
    return stack((1 .- e, zeros(T, N), zeros(T, N), sqrt.((1 .+ e) ./ (1 .- e))); dims=1)
end

function two_body_problem(u, p, t)
    q1, q2, p1, p2 = eachrow(u)
    denom = (q1 .^ 2 .+ q2 .^ 2) .^ (3 // 2)
    return stack((p1, p2, -q1 ./ denom, -q2 ./ denom); dims=1)
end

function hamiltonian(u::AbstractMatrix{T}) where {T}
    q1, q2, p1, p2 = eachrow(u)
    return @. T(1 // 2) * (p1^2 + p2^2) - T(1) / sqrt(q1^2 + q2^2)
end

function constraints(u, _)
    q1, q2, p1, p2 = eachrow(u)
    return reshape(q1 .* p2 .- q2 .* p1, 1, :)
end

function constraints_jacobian(u, _)
    q1, q2, p1, p2 = eachrow(u)
    q1 = reshape(q1, 1, size(q1)...)
    q2 = reshape(q2, 1, size(q2)...)
    p1 = reshape(p1, 1, size(p1)...)
    p2 = reshape(p2, 1, size(p2)...)
    return ArrayInterface.aos_to_soa(reshape(vcat(p2, -p1, -q2, q1), 1, 4, :))
end

function generate_training_data(; N::Int=64, T::Type{<:AbstractFloat}=Float64)
    @printf "setting up the TwoBodyProblem dataset\n"

    filepath = joinpath(@__DIR__, "../data", "two_body_problem_$(N)_$(T).jld2")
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

            if max_err > 1e-9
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

    H = hamiltonian(u0)
    period = maximum(@. 2π * (2 * abs(H))^(-3 / 2)) + Δt
    tspan = (0.0, period)

    @printf "tspan: (%g, %g)\n" tspan[1] tspan[2]

    init_g = constraints(u0, nothing)
    constraints_corrected = (u, t) -> constraints(u, t) .- init_g
    callback = ManifoldProjection(
        constraints_corrected;
        save=true,
        manifold_jacobian=constraints_jacobian,
        single_factorize=false,
    )

    prob = ODEProblem(two_body_problem, u0, tspan, nothing)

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

    max_err > 1e-9 && error("max_err: $(max_err) is too large...")

    prob = ODEProblem(two_body_problem, u0, (0.0f0, 250.0f0), nothing)
    long_term_sol = solve(prob, Rodas5(); callback, abstol=1e-12, reltol=1e-12, saveat=0.01)

    @printf "solving the problem for ground truth (0.0, 250.0)\n"

    target_points_gt, target_tsteps_gt =
        ManifoldNeuralODEs.unique_points(long_term_sol; saveat=0.01)
    max_err = maximum(
        Base.Fix1(maximum, abs),
        constraints_corrected.(target_points_gt, target_tsteps_gt),
    )
    @printf "max_err of constraints for ground truth (0.0, 250.0): %g\n" max_err

    mkpath(dirname(filepath))
    jldsave(filepath; target_points, target_tsteps, target_points_gt, target_tsteps_gt)

    @printf "saved the data to %s!\n" filepath

    return target_points, target_tsteps, target_points_gt, target_tsteps_gt
end

function train_model(
    kind::Symbol;
    seed::Int=1234,
    # Optimization
    minibatch_optimizer=Optimisers.Adam(0.001f0),
    minibatch_epochs=100,
    minibatch_scheduler=CosAnneal(
        minibatch_optimizer.eta,
        minibatch_optimizer.eta / 10,
        minibatch_epochs * 25,
    ),
    # fullbatch_optimizer=Descent(0.0003f0),
    fullbatch_optimizer=BFGS(;
        linesearch=LineSearches.HagerZhang(),
        initial_stepnorm=0.01f0,
    ),
    fullbatch_maxiters=2000,
    # Dataloader options
    time_length_each::Int=16,
    tjump::Int=2,
    # Model options
    nhidden::Int=3,
    hidden_dims::Int=64,
    solver=Tsit5(),
    gamma=0.05f0,
    ode_solver_options=(; abstol=1e-5, reltol=1e-3, save_everystep=false, verbose=false),
    # Plotting/Visualization
    print_every=100,
    ckpt_every=100,
    max_checkpoints=5,
    plot_every=500,
    expt_dir=joinpath(@__DIR__, "..", "results", "two_body_problem"),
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

    target_points, target_tsteps, target_points_gt, target_tsteps_gt =
        generate_training_data()
    target_points = map(Broadcast.BroadcastFunction(Float32), target_points)
    target_tsteps = Float32.(target_tsteps)

    u0_data, ts_data, target_data = ManifoldNeuralODEs.split_data_into_overlapping_batches(
        target_points,
        target_tsteps,
        time_length_each,
        tjump,
    )
    device_iterator = DeviceIterator(cpu_device(), zip(u0_data, ts_data, target_data))

    base_model = Chain(
        Dense(4 => hidden_dims, gelu),
        [Dense(hidden_dims => hidden_dims, gelu) for _ = 1:(nhidden-1)]...,
        Dense(hidden_dims => 2),
    )
    second_order_model = SecondOrderDynamics(base_model)

    constraints_in_loss = startswith(string(kind), "soft_constraints")
    kind = constraints_in_loss ? Symbol(string(kind)[18:end]) : kind

    if kind == :vanilla
        node = NeuralODE(
            second_order_model,
            extrema(target_tsteps),
            solver;
            ode_solver_options...,
        )
    elseif kind == :projected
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
    elseif kind == :stabilized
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

    long_tsteps = Float32.(0.0:0.01:250.0)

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

@main function main(
    kind::String="projected";
    seed::Int=1234,
    minibatch_epochs::Int=100,
    fullbatch_maxiters::Int=250,
)
    train_model(Symbol(kind); seed, minibatch_epochs, fullbatch_maxiters)
end
