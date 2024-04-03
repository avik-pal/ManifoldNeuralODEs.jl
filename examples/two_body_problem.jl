using BatchedRoutines, ComponentArrays, FastClosures, Lux, ManifoldNeuralODEs,
      OrdinaryDiffEq, ParameterSchedulers, Random, SciMLSensitivity, StableRNGs, Statistics
using Optimization, OptimizationOptimisers, OptimizationOptimJL, Optimisers
using CairoMakie, Printf
# using LuxCUDA

const gdev = gpu_device()

const rng = StableRNG(0)

# Two Body Problem
function two_body_dynamics(u::AbstractMatrix, p, t)
    q1, q2, p1, p2 = eachrow(u)
    return stack(
        (p1, p2, -q1 ./ (q1 .^ 2 .+ q2 .^ 2) .^ (3 / 2),
            -q2 ./ (q1 .^ 2 .+ q2 .^ 2) .^ (3 / 2));
        dims=1)
end

function hamiltonian(u::AbstractMatrix{T}) where {T}
    q1, q2, p1, p2 = eachrow(u)
    return @. T(1 // 2) * (p1^2 + p2^2) - T(1) / sqrt(q1^2 + q2^2)
end

function initial_conditions(N::Int, ::Type{T}=Float32) where {T}
    e = 1 // 2 .+ rand(rng, T, N) ./ 5  # eccentricity drawn from [0.5, 0.7]
    return (stack((1 .- e, zeros(T, N), zeros(T, N), sqrt.((1 .+ e) ./ (1 .- e))); dims=1))
end

function constraints(u, t)
    q1, q2, p1, p2 = eachrow(u)
    return reshape(q1 .* p2 .- q2 .* p1, 1, :)
end

function constraints_jacobian(u, t)
    q1, q2, p1, p2 = eachrow(u)
    return reshape(stack((p2, -p1, -q2, q1); dims=1), 1, 4, :)
end

## TODO: Train on larger datasets
u0_train_generator = initial_conditions(128, Float64)  # For High Accuracy
u0_train = Float32.(u0_train_generator)
H₀ = hamiltonian(u0_train_generator)
period = maximum(@. 2π * (2 * abs(H₀))^(-3 / 2))  # We want one full period for each trajectory
const tsteps = Float32.(collect(0.0:0.1:(period)))

# Generate Training Data
cb_generator = SimpleManifoldProjection(
    (u, t) -> constraints(u, t) .- constraints(u0_train_generator, 0.0);
    save=false, abstol=1e-12, reltol=1e-12)
prob_generator = ODEProblem(two_body_dynamics, u0_train_generator, extrema(tsteps))
sol_train_high_accuracy = solve(prob_generator, Vern9(); callback=cb_generator)

sol_train_high_accuracy2 = solve(
    remake(prob_generator; tspan=(0.0, 5period)), Vern9(); callback=cb_generator)

target_points = map(Base.Fix1(broadcast, Float32), sol_train_high_accuracy(tsteps).u)

# Plotting
function plot_trajectories(pred_traj, title; N=1, tsteps=tsteps, true_trajectory=nothing)
    fig = Figure(; size=(516 * (2 - (true_trajectory === nothing)), 516))
    ax = CairoMakie.Axis(fig[1, 1]; xlabel="x", ylabel="y")
    pred_traj = Array(pred_traj(tsteps))
    for i in 1:min(N, size(pred_traj, 2))
        lines!(ax, pred_traj[1, i, :], pred_traj[2, i, :]; colormap=:seaborn_bright)
    end

    if true_trajectory !== nothing
        ax.title = "Predicted Trajectory"
        ax = CairoMakie.Axis(fig[1, 2]; xlabel="x", ylabel="y")
        true_trajectory = Array(true_trajectory(tsteps))
        for i in 1:min(N, size(true_trajectory, 2))
            lines!(ax, true_trajectory[1, i, :],
                true_trajectory[2, i, :]; colormap=:seaborn_bright)
        end
        ax.title = "True Trajectory"
    end

    fig[0, :] = Label(fig, title; font=:bold, fontsize=20, tellwidth=false)
    return fig
end

plot_trajectories(sol_train_high_accuracy2, "Ground Truth"; N=16, tsteps=0.0:0.01:(5period))

# Training Helpers
function loss_neuralode_no_penalty_ms(model, u0, target, ps, st)
    preds, loss_ms = ManifoldNeuralODEs.multiple_shooting(
        model, ps, st, target, tsteps; n_shoots=3, λ=eltype(u0)(100))
    loss = eltype(u0)(0)
    for i in eachindex(preds)
        loss += mean(abs2, preds[i] .- target[i])
    end
    loss /= length(preds)
    return loss + loss_ms, loss, loss_ms
end

function loss_neuralode_no_penalty(model, u0, target, ps, st)
    preds = first(model(u0, ps, st)).u
    loss_ms = eltype(u0)(0)
    loss = eltype(u0)(0)
    for i in eachindex(preds)
        loss += mean(abs2, preds[i] .- target[i])
    end
    loss /= length(preds)
    return loss + loss_ms, loss, loss_ms
end

n_hidden = 6
hidden_dims = 32

model = Chain(Dense(4 => hidden_dims, gelu),
    [Dense(hidden_dims, hidden_dims, gelu) for _ in 1:(n_hidden - 1)]...,
    Dense(hidden_dims => 4))

hnn_model = Chain(Dense(4 => hidden_dims, gelu),
    [Dense(hidden_dims, hidden_dims, gelu) for _ in 1:(n_hidden - 1)]...,
    Dense(hidden_dims => 1))

function train_model(node, name::String, rng, u0, target; print_freq=10,
        doplot=true, node_test=node, ps_resume=nothing)
    ps, st = Lux.setup(rng, node)
    if ps_resume === nothing
        ps = ComponentArray(ps)
    else
        ps = ComponentArray(ps_resume)
    end

    # First train with MS then with the full loss
    opt_node_ms = @closure (ps, _) -> begin
        return loss_neuralode_no_penalty_ms(node, u0, target, ps, st)
    end
    opt_f = OptimizationFunction(opt_node_ms, AutoZygote())
    opt_prob = OptimizationProblem(opt_f, ps, nothing)

    timer_ms = Ref(0.0)
    node_cb = @closure (state, loss, loss_main, loss_ms) -> begin
        t1 = time()
        if state.iter % print_freq == 0
            @printf "%25s %10s Iteration: %05d %10s Loss: %12g %10s Loss MS: %12g %10s Time Elapsed: %6fs\n" name "" state.iter "" loss_main "" loss_ms "" (time()-timer_ms[])
            if doplot
                sol = first(node_test(u0, state.u, st))
                display(plot_trajectories(sol, "[$name] Predicted Trajectory"; N=3,
                    tsteps=0.0:0.001:last(target_tspan)))
            end
        end
        timer_ms[] -= time() - t1
        return false  # TODO: early stopping
    end

    timer_ms[] = time()
    opt_result = solve(opt_prob, Optimisers.Adam(0.005f0); callback=node_cb, maxiters=150)
    timer_ms[] = time() - timer_ms[]
    ps = opt_result.u

    # Now train with the full loss
    opt_node = @closure (ps, _) -> begin
        return loss_neuralode_no_penalty(node, u0, target, ps, st)
    end

    opt_f = OptimizationFunction(opt_node, AutoZygote())
    opt_prob = OptimizationProblem(opt_f, ps, nothing)

    start_lr = 1.0f-3
    end_lr = 1.0f-5
    total_epochs = 1500
    lr_sched = Exp(start_lr, typeof(start_lr)((end_lr / start_lr)^(1 / (total_epochs - 1))))

    timer = Ref(0.0)
    node_cb = @closure (state, loss, loss_main, loss_ms) -> begin
        t1 = time()
        if state.iter % print_freq == 0
            @printf "%25s %10s Iteration: %05d %10s Loss: %12g %10s Loss MS: %12g %10s Time Elapsed: %6fs\n" name "" state.iter "" loss_main "" loss_ms "" (time() -
                                                                                                                                                            timer[]+timer_ms[])
            if doplot
                sol = first(node_test(u0, state.u, st))
                display(plot_trajectories(sol, "[$name] Predicted Trajectory"; N=3,
                    tsteps=0.0:0.001:last(target_tspan)))
            end
        end
        if state.original isa NamedTuple || state.original isa Optimisers.Leaf
            Optimisers.adjust!(state.original, lr_sched(state.iter))
        end
        timer[] -= time() - t1
        return false  # TODO: early stopping
    end

    timer[] = time()
    opt_result = solve(
        opt_prob, Optimisers.Adam(start_lr); callback=node_cb, maxiters=total_epochs)

    opt_prob = OptimizationProblem(opt_f, opt_result.u, nothing)
    opt_result2 = solve(opt_prob, OptimizationOptimJL.LBFGS();
        callback=node_cb, maxiters=250, allow_f_increases=true)

    return opt_result2.u
end

const target_tspan = (0.0f0, Float32(5period))

# Testing Different Models
#    1. Vanilla Neural ODE
#    2. Hamiltonian Neural ODE
#    3. Stabilized Neural ODE
#    4. Manifold Projected Neural ODE
# TODO: Augmented versions for all of these

## 1. Vanilla Neural ODE -- 1660s
node = NeuralODE(model, extrema(tsteps), Tsit5(); abstol=1e-3, reltol=1e-3,
    saveat=tsteps, sensealg=InterpolatingAdjoint(; autojacvec=ReverseDiffVJP(true)))
node_test = NeuralODE(model, target_tspan, Vern7(); abstol=1e-6, reltol=1e-6)
ps_node = train_model(
    node, "Vanilla NeuralODE", Xoshiro(0), u0_train, target_points; node_test=node_test)

## 2. Hamiltonian Neural ODE

## 3. Stabilized
snode = StabilizedNeuralODE(model, constraints, 1.0f0, extrema(tsteps),
    Tsit5(); manifold_jacobian=constraints_jacobian, saveat=tsteps,
    sensealg=InterpolatingAdjoint(; autojacvec=ReverseDiffVJP(true)), abstol=1e-3, reltol=1e-3)
snode_test = StabilizedNeuralODE(
    model, constraints, 1.0f0, target_tspan, Vern7(); abstol=1e-6, reltol=1e-6)
ps_snode = train_model(snode, "Stabilized NeuralODE", Xoshiro(0),
    u0_train, target_points; node_test=snode_test)

## 4. Manifold Projected Neural ODE
mnode = ManifoldProjectedNeuralODE(
    model, constraints, extrema(tsteps), Tsit5(); abstol=1e-3, reltol=1e-3,
    saveat=tsteps, sensealg=InterpolatingAdjoint(; autojacvec=ReverseDiffVJP(true)),
    manifold_jacobian=constraints_jacobian, verbose=true,
    # projection_alg=ManifoldNeuralODEs.RobustManifoldProjection{false},
    projection_kwargs=(; abstol=1e-3, reltol=1e-3))
mnode_test = ManifoldProjectedNeuralODE(
    model, constraints, target_tspan, Vern7(); abstol=1e-6,
    reltol=1e-6, projection_kwargs=(; abstol=1e-6, reltol=1e-6))
ps_mnode = train_model(mnode, "Manifold Projected NeuralODE", Xoshiro(0),
    u0_train, target_points; node_test=mnode_test)
