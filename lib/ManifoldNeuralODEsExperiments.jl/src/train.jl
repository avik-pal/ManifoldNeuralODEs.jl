function init_callback(
        print_freq, timer, iter, plotting_callback, scheduler, threshold, plot_every,
        tprev, name, mode, df, u0_test, test_targets, model_test, st_test)
    prev_timer = Ref(0.0)
    return (state, loss, loss_main, loss_ms, override_timer=nothing) -> begin
        t1 = time()
        if state.iter < 0 || state.iter % print_freq == 1 || override_timer !== nothing
            if u0_test !== nothing
                model_test__ = StatefulLuxLayer{true}(model_test, state.u, st_test)
                val_loss = loss_neuralode(model_test__, u0_test, test_targets, state.u)[1]
            else
                val_loss = Inf
            end

            time_elapsed = ifelse(
                override_timer === nothing, time() - timer[] + tprev[], override_timer)
            time_per_iteration = (time_elapsed - prev_timer[]) / min(iter[] + 1, print_freq)
            @info @sprintf "[%s] %10s\t%18s\tTotal Iter: %05d\tCur. Iter: %05d\tLoss: %12g\tLoss MS: %12g\tVal Loss: %12g\tTime Elapsed: %12fs  \tTime Per Iteration: %12.10fs\n" string(now()) name mode iter[] state.iter loss_main loss_ms val_loss time_elapsed time_per_iteration
            push!(df,
                [mode, iter[], state.iter, loss_main, loss_ms,
                    val_loss, time_elapsed, time_per_iteration])

            override_timer === nothing && (prev_timer[] = time_elapsed)
            plotting_callback(state, loss, loss_main, loss_ms;
                doplot=override_timer !== nothing || (state.iter % plot_every == 1), iter)
        end
        if state.original isa NamedTuple ||
           state.original isa Optimisers.Leaf && scheduler !== nothing
            lr_new = scheduler(state.iter)
            Optimisers.adjust!(state.original, lr_new)
        end
        timer[] += (time() - t1)
        iter[] += 1
        threshold === nothing && return false
        return loss ≤ threshold
    end
end

function train_model(model, u0, target, tsteps, cfg::ExperimentConfig;
        plotting_callback=nothing, test_tsteps=nothing,
        reinit_params::RP=(rng, x) -> x, ps_resume=nothing, model_test=nothing,
        constraints=nothing, u0_test=nothing, test_targets=nothing) where {RP}
    rng = StableRNG(cfg.seed)
    training_kwargs = construct_training_kwargs(cfg.training, u0)
    return train_model(model, rng, u0, target, tsteps; plotting_callback, test_tsteps,
        reinit_params, ps_resume, expt_dir=cfg.directory, model_test,
        constraints, u0_test, test_targets, training_kwargs...)
end

function train_model(model, rng::AbstractRNG, u0, target, tsteps;
        name="", print_freq=10, plot_every=print_freq, expt_dir=tempname(),
        ps_resume=nothing, single_shooting_threshold=nothing,
        multiple_shooting_threshold=single_shooting_threshold,
        n_shoots::Int=3, multiple_shooting_factor=100,
        multiple_shooting_maxiters=(250, 0), single_shooting_maxiters=(750, 50),
        optimisers_solver=(Optimisers.Adam(0.001), Optimisers.Adam(0.001)),
        optimisers_scheduler=(nothing, nothing),
        optim_solver=(Optim.LBFGS(), Optim.LBFGS()), plotting_callback=nothing,
        st_fixed_type=Val(true), constraints=nothing, # Used only for plotting
        model_test=nothing,
        test_tsteps=nothing, minibatch_size::Int=size(u0, 2),
        eltype_fn::EF=Lux.f64, reinit_params::RP=(rng, x) -> x,
        u0_test=nothing, test_targets=nothing) where {EF, RP}
    !isdir(expt_dir) && mkpath(expt_dir)

    if length(name) > 0
        @info @sprintf "[%s] Training %s.\n" string(now()) name
    end

    ps, st = Lux.setup(rng, model) |> eltype_fn
    if st_fixed_type isa Val{true}
        model_st = StatefulLuxLayer{true}(model, nothing, st)
    else
        model_st = StatefulLuxLayer{false}(model, nothing, st)
    end
    st_test = Lux.initialstates(rng, model_test) |> eltype_fn
    if ps_resume === nothing
        ps = ComponentArray(ps)
    else
        @info @sprintf "[%s] Resuming Training.\n" string(now())
        ps = ComponentArray(ps_resume) |> eltype_fn
    end
    ps = reinit_params(rng, ps)

    df = DataFrame(; mode=String[], total_iters=Int[], current_iter=Int[],
        loss=Float64[], loss_ms=Float64[], val_loss=Float64[],
        time_elapsed=Float64[], time_per_iteration=Float64[])

    @info @sprintf "[%s] Training Setup:\n" string(now())
    @info @sprintf "[%s] \t %20s => %s\n" string(now()) "# Parameters" length(ps)
    if hasfield(typeof(st), :₋₋₋kwargs₋₋₋)
        for kws in values(st.₋₋₋kwargs₋₋₋)
            for (k, v) in pairs(kws)
                @info @sprintf "[%s] \t %20s => %s\n" string(now()) k sprint(
                    show, v; context=(:compact => true, :limit => true))
            end
        end
        @info @sprintf "[%s] \t %20s => %s\n" string(now()) "MiniBatch Size" minibatch_size
        @info @sprintf "[%s] \t %20s => %s\n" string(now()) "N shoots" n_shoots
    end

    if hasfield(typeof(st_test), :₋₋₋kwargs₋₋₋)
        @info @sprintf "[%s] Inference Setup:\n" string(now())
        for kws in values(st_test.₋₋₋kwargs₋₋₋)
            for (k, v) in pairs(kws)
                @info @sprintf "[%s] \t %20s => %s\n" string(now()) k sprint(
                    show, v; context=(:compact => true, :limit => true))
            end
        end
    end

    model_st(u0, ps)
    @info @sprintf "[%s] Forward Pass Warmup Completed.\n" string(now())

    if plotting_callback === nothing
        if model_test !== nothing && test_tsteps !== nothing
            plotting_callback = (state, loss, loss_main, loss_ms; doplot, iter) -> begin
                if doplot
                    # u0_ = u0_test === nothing ? u0 : u0_test
                    u0_ = u0
                    sol = first(model_test(u0_, state.u, st_test))
                    name_ = name * " (Iteration: $(iter[]))"
                    fig = plot_trajectory(
                        test_tsteps, sol, name_; N=3, training_data=(target, tsteps),
                        train_end=last(tsteps), constraints)
                    path = joinpath(expt_dir, "training_iteration_$(iter[]).pdf")
                    save(path, fig)
                end
            end
        else
            plotting_callback = (args...; kwargs...) -> nothing
        end
    end

    dataloader = [(u0[:, B], [t[:, B] for t in target])
                  for B in Iterators.partition(1:size(u0, 2), minibatch_size)]

    # Training with Mutliple Shooting
    opt_node_ms = @closure (ps, _, u0_batch, target_batch) -> loss_neuralode_multiple_shooting(
        model_st, u0_batch, target_batch, ps; tsteps, n_shoots, λ=multiple_shooting_factor)
    opt_f = OptimizationFunction(opt_node_ms, Optimization.AutoZygote())
    opt_prob = OptimizationProblem(opt_f, ps, nothing)

    Zygote.gradient(first ∘ opt_node_ms, ps, nothing, u0, target)
    @info @sprintf "[%s] Gradient Computation Warmup for Multiple Shooting Completed.\n" string(now())

    timer = Ref(0.0)
    iter = Ref(0)
    tprev = Ref(0.0)
    cb_ms = init_callback(
        print_freq, timer, iter, plotting_callback, optimisers_scheduler[1],
        multiple_shooting_threshold, plot_every, tprev, name,
        "Multiple Shooting", df, u0_test, test_targets, model_test, st_test)

    @info @sprintf "[%s] Multiple Shooting Training Started.\n" string(now())
    println()

    if !iszero(multiple_shooting_maxiters[1])
        tprev[] = timer[]
        timer[] = time()
        opt_result = Optimization.solve(opt_prob, first(optimisers_solver),
            ncycle(dataloader, multiple_shooting_maxiters[1]); callback=cb_ms)
        timer[] = time() - timer[] + tprev[]
        ps = opt_result.u
    end

    println()
    if iter[] < multiple_shooting_maxiters[1]
        @info @sprintf "[%s] Multiple Shooting Training Completed. Converged to below threshold.\n" string(now())
    else
        if !iszero(multiple_shooting_maxiters[2])
            opt_prob = OptimizationProblem(opt_f, ps, nothing)
            # Train using Optim.jl
            tprev[] = timer[]
            timer[] = time()
            opt_result = Optimization.solve(opt_prob, first(optim_solver),
                ncycle(dataloader, multiple_shooting_maxiters[2]); callback=cb_ms)
            timer[] = time() - timer[] + tprev[]
            ps = opt_result.u
        end

        if iter[] - multiple_shooting_maxiters[1] < multiple_shooting_maxiters[2]
            @info @sprintf "[%s] Multiple Shooting Training Completed.\n" string(now())
        else
            @info @sprintf "[%s] Multiple Shooting Training Completed. Maxiters reached.\n" string(now())
        end
    end
    println()
    cb_ms((; original=nothing, u=ps, iter=-1),
        opt_node_ms(ps, nothing, u0, target)..., timer[])
    println()

    # Training with Single Shooting
    opt_node = @closure (ps, _, u0_batch, target_batch) -> loss_neuralode(
        model_st, u0_batch, target_batch, ps)
    opt_f = OptimizationFunction(opt_node, Optimization.AutoZygote())
    opt_prob = OptimizationProblem(opt_f, ps, nothing)

    Zygote.gradient(first ∘ opt_node, ps, nothing, u0, target)
    @info @sprintf "[%s] Gradient Computation Warmup for Single Shooting Completed.\n" string(now())

    cb_ss = init_callback(
        print_freq, timer, iter, plotting_callback, optimisers_scheduler[2],
        single_shooting_threshold, plot_every, tprev, name,
        "Single Shooting", df, u0_test, test_targets, model_test, st_test)

    @info @sprintf "[%s] Single Shooting Training Started.\n" string(now())
    println()

    if !iszero(single_shooting_maxiters[1])
        tprev[] = timer[]
        timer[] = time()
        opt_result = Optimization.solve(opt_prob, last(optimisers_solver),
            ncycle(dataloader, single_shooting_maxiters[1]); callback=cb_ss)
        timer[] = time() - timer[] + tprev[]
        ps = opt_result.u
    end

    println()
    if iter[] <
       single_shooting_maxiters[1] +
       multiple_shooting_maxiters[1] +
       multiple_shooting_maxiters[2]
        @info @sprintf "[%s] Single Shooting Training Completed. Converged to below threshold.\n" string(now())
    else
        if !iszero(single_shooting_maxiters[2])
            opt_prob = OptimizationProblem(opt_f, ps, nothing)
            tprev[] = timer[]
            timer[] = time()
            opt_result = Optimization.solve(opt_prob, last(optim_solver),
                ncycle(dataloader, single_shooting_maxiters[2]); callback=cb_ss)
            timer[] = time() - timer[] + tprev[]
            ps = opt_result.u
        end

        if iter[] - single_shooting_maxiters[1] < single_shooting_maxiters[2]
            @info @sprintf "[%s] Single Shooting Training Completed.\n" string(now())
        else
            @info @sprintf "[%s] Single Shooting Training Completed. Maxiters reached.\n" string(now())
        end
    end
    println()
    cb_ss(
        (; original=nothing, u=ps, iter=-1), opt_node(ps, nothing, u0, target)..., timer[])
    println()

    # Save the model
    save_path = joinpath(expt_dir, "trained_model.jld2")
    st_trained = (st_fixed_type === Val(true) ? model_st.st : model_st.st_any)
    ps_trained = ps
    JLD2.@save save_path {compress = true} ps_trained st_trained
    @info @sprintf "[%s] Model Saved to %s\n" string(now()) save_path

    # Save the logs to a file
    save_path = joinpath(expt_dir, "training_logs.csv")
    CSV.write(save_path, df)
    @info @sprintf "[%s] Training Logs Saved to %s\n" string(now()) save_path

    if st_fixed_type === Val(true)
        return StatefulLuxLayer{true}(model, ps, model_st.st)
    else
        return StatefulLuxLayer{false}(model, ps, model_st.st_any)
    end
end

function loss_neuralode_multiple_shooting(model, u0, target, ps; tsteps, n_shoots=3, λ=100)
    preds, loss_ms = multiple_shooting(model, ps, target, tsteps; n_shoots, λ=eltype(u0)(λ))
    loss = eltype(u0)(0)
    for i in eachindex(preds)
        loss += mean(
            abs2, vec(selectdim(preds[i], 1, 1:(size(target[i], 1)))) .- vec(target[i]))
    end
    loss /= length(preds)
    return loss + loss_ms, loss, loss_ms
end

function loss_neuralode(model, u0, target, ps)
    sol = model(u0, ps)
    preds = sol.u
    T = eltype(u0)
    length(preds) == 1 && return T(Inf), T(Inf), zero(T)
    loss = T(0)
    for i in eachindex(preds)
        loss += mean(
            abs2, vec(selectdim(preds[i], 1, 1:(size(target[i], 1)))) .- vec(target[i]))
    end
    loss /= length(preds)
    return loss, loss, zero(T)
end
