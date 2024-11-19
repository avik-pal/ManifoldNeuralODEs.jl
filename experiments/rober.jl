begin
    import Pkg
    Pkg.activate(@__DIR__)
    Pkg.instantiate()
    push!(LOAD_PATH, joinpath(@__DIR__, ".."))
    @info "Current Environment Stack:" LOAD_PATH
end

using ManifoldNeuralODEs,
    OrdinaryDiffEq,
    LinearAlgebra,
    Random,
    StableRNGs,
    Boltz,
    ComponentArrays,
    ArrayInterface,
    Setfield
using Optimization,
    OptimizationOptimJL,
    OptimizationOptimisers,
    LineSearches,
    ParameterSchedulers,
    LineSearches
using OnlineStats, Printf, Statistics
using JLD2

@isdefined(includet) ? includet("plotting.jl") : include("plotting.jl")
@isdefined(includet) ? includet("common.jl") : include("common.jl")

function rober(u, p, t)
    k₁, k₂, k₃ = p
    y₁, y₂, y₃ = eachrow(u)
    dy₁ = @. -k₁ * y₁ + k₃ * y₂ * y₃
    dy₂ = @. k₁ * y₁ - k₂ * y₂^2 - k₃ * y₂ * y₃
    dy₃ = @. k₂ * y₂^2
    return stack((dy₁, dy₂, dy₃); dims=1)
end

function constraints(u, _)
    y₁, y₂, y₃ = eachrow(u)
    return reshape(y₁ .+ y₂ .+ y₃ .- 1, 1, :)
end

function initial_conditions(rng::AbstractRNG, ::Type{T}, N::Int) where {T}
    y₁ = rand(rng, T, N)
    y₂ = rand(rng, T, N)
    y₃ = 1 .- y₁ .- y₂
    return stack((y₁, y₂, y₃); dims=1)
end

function generate_training_data(; N::Int=64, T::Type{<:AbstractFloat}=Float64)
    @printf "setting up the RobertsonDAE dataset\n"

    filepath = joinpath(@__DIR__, "../data", "robertsondae_$(N)_$(T).jld2")
    if isfile(filepath)
        @printf "found stored data, loading it!\n"
        target_points = load(filepath, "target_points")
        target_tsteps = load(filepath, "target_tsteps")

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
            return target_points, target_tsteps
        end
    end

    @printf "dataset not found, generating it!\n"

    u0 = initial_conditions(StableRNG(1234), T, N)
    Δt = 0.1
    tspan = (1e-5, 10.0)

    @printf "tspan: (%g, %g)\n" tspan[1] tspan[2]

    init_g = constraints(u0, nothing)
    constraints_corrected = (u, t) -> constraints(u, t) .- init_g
    callback = ManifoldProjection(constraints_corrected; save=true, single_factorize=false)

    prob = ODEProblem(rober, u0, tspan, (0.04, 3e7, 1e4))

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

    mkpath(dirname(filepath))
    jldsave(filepath; target_points, target_tsteps)

    @printf "saved the data to %s!\n" filepath

    return target_points, target_tsteps
end

# XXX: Save to a csv file
function train_model(
    kind::Symbol;
    seed::Integer=1234,
    # Optimization
    minibatch_optimizer=Optimisers.Adam(0.001f0),
    minibatch_epochs=100,
    minibatch_scheduler=CosAnneal(
        minibatch_optimizer.eta,
        minibatch_optimizer.eta / 10,
        minibatch_epochs * 25,
    ),
    fullbactch_optimizer=BFGS(),
    fullbatch_maxiters=250,
    # Dataloader options
    time_length_each::Integer=16,
    tjump::Integer=2,
    # Model options
    # XXX: Better solver????
    nhidden::Integer=3,
    hidden_dims::Integer=64,
    solver=Tsit5(),
    gamma=1.0f0,
    ode_solver_options=(; abstol=1e-5, reltol=1e-3, save_everystep=false),
    # Plotting/Visualization
    print_every=25,
    ckpt_every=100,
    max_checkpoints=5,
    plot_every=100,
    expt_dir=joinpath(@__DIR__, "..", "results"),
)
    rng = Random.default_rng()
    Random.seed!(rng, seed)

    dir_name = "robertsondae_seed-$(seed)_kind-$(kind)"
    kind == :stabilized && (dir_name *= "_gamma-$(gamma)")
    expt_dir = joinpath(expt_dir, dir_name)
    mkpath(expt_dir)
    @printf "Experiment directory: %s\n" expt_dir

    target_points, target_tsteps = generate_training_data()
    target_points = map(Broadcast.BroadcastFunction(Float64), target_points)
    target_tsteps = Float64.(target_tsteps)

    u0_data, ts_data, target_data = ManifoldNeuralODEs.split_data_into_overlapping_batches(
        target_points,
        target_tsteps,
        time_length_each,
        tjump,
    )
    device_iterator = DeviceIterator(cpu_device(), zip(u0_data, ts_data, target_data))

    model = Layers.MLP(3, (ntuple(Returns(hidden_dims), nhidden)..., 3), gelu)

    if kind == :vanilla
        node = NeuralODE(model, extrema(target_tsteps), solver; ode_solver_options...)
    elseif kind == :projected
        node = ManifoldProjectedNeuralODE(
            model,
            constraints,
            extrema(target_tsteps),
            solver;
            jacobian_ad=AutoForwardDiff(),
            ode_solver_options...,
        )
    elseif kind == :stabilized
        node = StabilizedNeuralODE(
            model,
            constraints,
            gamma,
            extrema(target_tsteps),
            solver;
            jacobian_ad=AutoForwardDiff(),
            ode_solver_options...,
        )
    else
        error("Unknown kind of model: $(kind)")
    end

    model = ArbitraryTimeNeuralODE(node)

    ps, st = Lux.setup(rng, model)
    ps = ComponentArray(ps)

    smodel = StatefulLuxLayer{true}(model, nothing, st)

    function loss_function(θ, (u0s, ts, targets))
        pred = smodel((u0s, ts), θ)
        return ManifoldNeuralODEs.compute_mse_loss(pred.u, targets)
    end

    loss_initial = loss_function(ps, (target_points[1], target_tsteps, target_points))

    # Minibatch Training
    @printf "Starting Minibatch Training...\n"

    running_loss = OnlineStats.CircBuff(eltype(loss_initial), print_every; rev=true)
    lr_buff = OnlineStats.CircBuff(eltype(minibatch_scheduler(1)), print_every; rev=true)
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
            if mod1(opt_state.iter, plot_every) == 1 || force_plot
                long_tsteps = Float64.(1e-5:1.0:1e2)
                model_pred = @set model.node.solver = Rodas4P()
                pred_traj = first(
                    model_pred(
                        (target_points[1], (first(long_tsteps), last(long_tsteps))),
                        opt_state.u,
                        Lux.testmode(st),
                    ),
                )
                fig = plot_trajectory(
                    long_tsteps,
                    pred_traj;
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

    simple_callback =
        (opt_state, loss) -> begin
            elapsed_time = time() - cur_time
            fit!(running_time, elapsed_time)

            if minibatch_scheduler !== nothing
                eta = minibatch_scheduler(opt_state.iter)
                Optimisers.adjust!(opt_state.original, eta)
            else
                eta = minibatch_optimizer.eta
            end

            fit!(running_loss, loss)
            fit!(lr_buff, eta)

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

                @printf(
                    "[Minibatch Training] [%6d]\tLoss: %9f (%9f ± %9f)\tLR: %9f \
                     (%9f ± %9f)\tNFE: %g (%g ± %g)\tTime (s/iter): %9f (%9f ± \
                     %9f)\n",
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
                    time_std
                )
            end

            plotting_callback(opt_state, get_sensible_estimator(mean, running_loss))
            checkpoint_callback(opt_state, get_sensible_estimator(mean, running_loss))

            cur_time = time()
            return false
        end

    opt_func = OptimizationFunction(loss_function, AutoZygote())
    opt_prob = OptimizationProblem(opt_func, ps, device_iterator)

    res_minibatch = solve(
        opt_prob,
        minibatch_optimizer;
        epochs=minibatch_epochs,
        callback=simple_callback,
    )

    final_loss =
        loss_function(res_minibatch.u, (target_points[1], target_tsteps, target_points))
    @printf "Minibatch Training Completed. Final Loss: %9f\n" final_loss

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

                @printf(
                    "[Fullbatch Training %s] [%6d]\tLoss: %9f (%9f ± %9f)\tNFE: %g (%g \
                     ± %g)\tTime (s/iter): %9f (%9f ± %9f)\n",
                    phase,
                    opt_state.iter,
                    loss,
                    loss_mean,
                    loss_std,
                    nfe,
                    nfe_mean,
                    nfe_std,
                    elapsed_time,
                    time_mean,
                    time_std
                )
            end

            # XXX: Use validation loss here
            plotting_callback(opt_state, get_sensible_estimator(mean, running_loss))
            checkpoint_callback(opt_state, get_sensible_estimator(mean, running_loss))

            cur_time = time()
            return false
        end

    # Fullbatch Training Phase I
    @printf "Starting Fullbatch Training Phase I...\n"
    opt_prob = OptimizationProblem(
        opt_func,
        res_minibatch.u,
        (target_points[1], target_tsteps, target_points),
    )
    res_fullbatch = solve(
        opt_prob,
        minibatch_optimizer;
        epochs=fullbatch_maxiters,
        callback=simple_callback,
    )

    loss_after_fullbatch1 =
        loss_function(res_fullbatch.u, (target_points[1], target_tsteps, target_points))
    force_plot = true
    plotting_callback((u=res_fullbatch.u, iter=-1), loss_after_fullbatch1)
    force_plot = false

    # Fullbatch Training Phase II
    @printf "Starting Fullbatch Training Phase II...\n"
    phase = "II"

    opt_prob = OptimizationProblem(
        opt_func,
        res_fullbatch.u,
        (target_points[1], target_tsteps, target_points),
    )

    res_fullbatch = solve(
        opt_prob,
        fullbactch_optimizer;
        maxiters=fullbatch_maxiters,
        callback=simple_callback,
        allow_f_increases=true,
    )

    final_loss =
        loss_function(res_fullbatch.u, (target_points[1], target_tsteps, target_points))
    @printf "Training Completed. Final Loss: %9f\n" final_loss

    force_plot = true
    plotting_callback((u=res_fullbatch.u, iter=-1), final_loss)

    return res_fullbatch.u
end

train_model(:vanilla; seed=1234, minibatch_epochs=100, fullbatch_maxiters=250)

train_model(:projected; seed=1234, minibatch_epochs=100, fullbatch_maxiters=250)

train_model(:stabilized; seed=1234, minibatch_epochs=100, fullbatch_maxiters=250)
