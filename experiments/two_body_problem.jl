begin
    import Pkg
    Pkg.activate(@__DIR__)
    Pkg.instantiate()
    push!(LOAD_PATH, joinpath(@__DIR__, ".."))
    @info "Current Environment Stack:" LOAD_PATH
end

using ManifoldNeuralODEs, OrdinaryDiffEq, LinearAlgebra, Random, StableRNGs, Boltz,
      ComponentArrays, ArrayInterface
using Optimization, OptimizationOptimJL, OptimizationOptimisers, LineSearches,
      ParameterSchedulers
using OnlineStats, Printf, Statistics
using JLD2

@isdefined(includet) ? includet("plotting.jl") : include("plotting.jl")
@isdefined(includet) ? includet("common.jl") : include("common.jl")

function initial_conditions(rng::AbstractRNG, ::Type{T}, N::Int) where {T}
    e = (1 // 2) .+ (rand(rng, T, N) ./ 5) # eccentricity drawn from [0.5, 0.7]
    return stack(
        (
            1 .- e,
            zeros(T, N),
            zeros(T, N),
            sqrt.((1 .+ e) ./ (1 .- e))
        );
        dims=1
    )
end

function two_body_problem(u, p, t)
    q1, q2, p1, p2 = eachrow(u)
    denom = (q1 .^ 2 .+ q2 .^ 2) .^ (3 // 2)
    return stack(
        (
            p1,
            p2,
            -q1 ./ denom,
            -q2 ./ denom
        );
        dims=1
    )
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
    return ArrayInterface.aos_to_soa(reshape(stack((p2, -p1, -q2, q1); dims=1), 1, 4, :))
end

function generate_training_data(; N::Int=64, T::Type{<:AbstractFloat}=Float64)
    @info "setting up the TwoBodyProblem dataset"

    filepath = joinpath(@__DIR__, "../data", "two_body_problem_$(N)_$(T).jld2")
    if isfile(filepath)
        @info "found stored data, loading it!"
        target_points = load(filepath, "target_points")
        target_tsteps = load(filepath, "target_tsteps")

        u0 = target_points[1]
        init_g = constraints(u0, nothing)
        constraints_corrected = (u, t) -> constraints(u, t) .- init_g
        max_err = maximum(
            Base.Fix1(maximum, abs), constraints_corrected.(target_points, target_tsteps))
        @info "max_err: $(max_err)"

        if max_err > 1e-9
            @warn "max_err: $(max_err) is too large, regenerating the data!"
            rm(filepath)
        else
            return target_points, target_tsteps
        end
    end

    @info "dataset not found, generating it!"

    u0 = initial_conditions(StableRNG(1234), T, N)
    Δt = 0.1

    H = hamiltonian(u0)
    period = maximum(@. 2π * (2 * abs(H))^(-3 / 2)) + Δt
    tspan = (0.0, period)

    @info "tspan: $(tspan)"

    init_g = constraints(u0, nothing)
    constraints_corrected = (u, t) -> constraints(u, t) .- init_g
    callback = ManifoldProjection(
        constraints_corrected; save=true, manifold_jacobian=constraints_jacobian,
        single_factorize=false)

    prob = ODEProblem(two_body_problem, u0, tspan, nothing)

    @info "solving the problem"

    sol = solve(prob; callback, abstol=1e-12, reltol=1e-12, saveat=Δt, tstops=Δt)

    @info "solving the problem completed!"

    @info "cleaning up the solution"

    target_points, target_tsteps = ManifoldNeuralODEs.unique_points(sol; saveat=Δt)
    max_err = maximum(
        Base.Fix1(maximum, abs), constraints_corrected.(target_points, target_tsteps))
    @info "max_err: $(max_err)"

    max_err > 1e-9 && error("max_err: $(max_err) is too large...")

    mkpath(dirname(filepath))
    jldsave(filepath; target_points, target_tsteps)

    @info "saved the data to $(filepath)!"

    return target_points, target_tsteps
end

function train_model(
        kind::Symbol;
        seed::Integer=1234,
        # Optimization
        minibatch_optimizer=Optimisers.Adam(0.005f0),
        minibatch_epochs=100,
        minibatch_scheduler=CosAnneal(
            minibatch_optimizer.eta, minibatch_optimizer.eta / 10, minibatch_epochs * 25
        ),
        fullbactch_optimizer=LBFGS(), fullbatch_maxiters=250,
        # Dataloader options
        time_length_each::Integer=16, tjump::Integer=2,
        # Model options
        nhidden::Integer=3, hidden_dims::Integer=64, solver=Tsit5(), gamma=1.0f0,
        ode_solver_options=(; abstol=1e-5, reltol=1e-3, save_everystep=false),
        # Plotting/Visualization
        plot_to_file=!isdefined(Main, :VSCodeServer),
        print_every=25
)
    rng = Random.default_rng()
    Random.seed!(rng, seed)

    target_points, target_tsteps = generate_training_data()
    target_points = map(Broadcast.BroadcastFunction(Float32), target_points)
    target_tsteps = Float32.(target_tsteps)

    u0_data, ts_data, target_data = ManifoldNeuralODEs.split_data_into_overlapping_batches(
        target_points, target_tsteps, time_length_each, tjump)
    device_iterator = DeviceIterator(cpu_device(), zip(u0_data, ts_data, target_data))

    base_model = Layers.MLP(4, (ntuple(Returns(hidden_dims), nhidden)..., 2), tanh)
    second_order_model = SecondOrderDynamics(base_model)

    if kind == :vanilla
        node = NeuralODE(
            second_order_model, extrema(target_tsteps), solver;
            ode_solver_options...
        )
    elseif kind == :projected
        node = ManifoldProjectedNeuralODE(
            second_order_model, constraints, extrema(target_tsteps), solver;
            manifold_jacobian=constraints_jacobian, jacobian_ad=AutoForwardDiff(),
            ode_solver_options...
        )
    elseif kind == :stabilized
        node = StabilizedNeuralODE(
            second_order_model, constraints, gamma, extrema(target_tsteps), solver;
            manifold_jacobian=constraints_jacobian, jacobian_ad=AutoForwardDiff(),
            ode_solver_options...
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

    # TODO: Plotting in Callback
    # TODO: Save Trained Model

    # Minibatch Training
    @printf "Starting Minibatch Training...\n"

    running_loss = OnlineStats.CircBuff(eltype(loss_initial), print_every; rev=true)
    lr_buff = OnlineStats.CircBuff(eltype(minibatch_scheduler(1)), print_every; rev=true)
    running_time = OnlineStats.CircBuff(Float64, print_every; rev=true)
    cur_time = time()

    simple_callback = (opt_state, loss) -> begin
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

        if mod1(opt_state.iter, print_every) == 1
            loss_mean = get_sensible_estimator(mean, running_loss)
            loss_std = get_sensible_estimator(std, running_loss)

            eta_mean = get_sensible_estimator(mean, lr_buff)
            eta_std = get_sensible_estimator(std, lr_buff)

            time_mean = get_sensible_estimator(mean, running_time)
            time_std = get_sensible_estimator(std, running_time)

            @printf "[Minibatch Training] [%6d]\tLoss: %.6f (%.6f ± %.6f)\tLR: %.6f \
                     (%.6f ± %.6f)\tTime (s/iter): %.6f (%.6f ± \
                     %.6f)\n" opt_state.iter loss loss_mean loss_std eta eta_mean eta_std elapsed_time time_mean time_std
        end

        cur_time = time()
        return false
    end

    opt_func = OptimizationFunction(loss_function, AutoZygote())
    opt_prob = OptimizationProblem(opt_func, ps, device_iterator)

    res_minibatch = solve(
        opt_prob, minibatch_optimizer;
        maxiters=minibatch_epochs, callback=simple_callback
    )

    final_loss = loss_function(
        res_minibatch.u, (target_points[1], target_tsteps, target_points))
    @printf "Minibatch Training Completed. Final Loss: %.6f\n" final_loss

    # Fullbatch Training
    @printf "Starting Fullbatch Training...\n"
    running_loss = OnlineStats.CircBuff(eltype(loss_initial), print_every; rev=true)
    running_time = OnlineStats.CircBuff(Float64, print_every; rev=true)
    cur_time = time()

    simple_callback = (opt_state, loss) -> begin
        elapsed_time = time() - cur_time
        fit!(running_time, elapsed_time)
        fit!(running_loss, loss)

        if mod1(opt_state.iter, print_every) == 1
            loss_mean = get_sensible_estimator(mean, running_loss)
            loss_std = get_sensible_estimator(std, running_loss)

            time_mean = get_sensible_estimator(mean, running_time)
            time_std = get_sensible_estimator(std, running_time)

            @printf "[Fullbatch Training] [%6d]\tLoss: %.6f (%.6f ± %.6f)\tTime (s/iter): \
                     %.6f (%.6f ± %.6f)\n" opt_state.iter loss loss_mean loss_std elapsed_time time_mean time_std
        end

        cur_time = time()
        return false
    end

    opt_prob = OptimizationProblem(
        opt_func, res_minibatch.u, (target_points[1], target_tsteps, target_points))

    res_fullbatch = solve(
        opt_prob, fullbactch_optimizer;
        maxiters=fullbatch_maxiters, callback=simple_callback, allow_f_increases=true
    )

    final_loss = loss_function(
        res_fullbatch.u, (target_points[1], target_tsteps, target_points))
    @printf "Training Completed. Final Loss: %.6f\n" final_loss

    return res_fullbatch.u
end

train_model(
    :vanilla;
    seed=1234, minibatch_epochs=100, fullbatch_maxiters=250
)

train_model(
    :projected;
    seed=1234, minibatch_epochs=100, fullbatch_maxiters=250
)

train_model(
    :stabilized;
    seed=1234, minibatch_epochs=100, fullbatch_maxiters=250
)
