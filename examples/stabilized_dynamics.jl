using BatchedRoutines, ComponentArrays, FastClosures, Lux, ManifoldNeuralODEs,
      OrdinaryDiffEq, ParameterSchedulers, Random, SciMLSensitivity, SimpleNonlinearSolve,
      StableRNGs, Statistics
using Optimization, OptimizationOptimisers, OptimizationOptimJL, Optimisers
using CairoMakie, Printf

const gdev = gpu_device()
const rng = StableRNG(0)

# Define the problem
u0_1 = rand(Float32, 1, 32)
u0_2 = sqrt.(2 .- u0_1 .^ 2)
u0 = vcat(u0_1, u0_2)

f(u, p, t) = vcat(u[2:2, :], -u[1:1, :])

g(u, t) = reshape(u[1, :] .^ 2 .+ u[2, :] .^ 2 .- 2, 1, :)

g_jac(u, t) = reshape(2 .* u, 1, size(u)...)

cb = SimpleManifoldProjection(g; save=false, abstol=1e-6, reltol=1e-3)

prob = ODEProblem(f, u0, (0.0f0, 5.0f0))
sol_true = solve(prob, Vern7(); callback=cb, saveat=0.1)

const tsteps = sol_true.t

target_points = map(Base.Fix1(broadcast, Float32), sol_true(tsteps).u)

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

plot_trajectories(sol_true, "Ground Truth"; N=16, tsteps=0.0:0.01:5.0)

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

model = Chain(Dense(2 => 128, gelu), Dense(128 => 128, gelu), Dense(128 => 2))

hnn_model = Chain(Dense(2 => 128, gelu), Dense(128 => 128, gelu), Dense(128 => 1))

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
    opt_result = solve(opt_prob, Optimisers.Adam(1.0f-3); callback=node_cb, maxiters=200)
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
    total_epochs = 1000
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
        callback=node_cb, maxiters=100, allow_f_increases=true)

    return opt_result2.u
end

const target_tspan = (0.0f0, 100.0f0)

## 1. Vanilla Neural ODE -- 433s
node = NeuralODE(
    model, Float32.(prob.tspan), Tsit5(); abstol=1e-3, reltol=1e-3, saveat=tsteps,
    sensealg=InterpolatingAdjoint(; autojacvec=ReverseDiffVJP(true)))
node_test = NeuralODE(model, target_tspan, Tsit5(); abstol=1e-6, reltol=1e-3)
ps_node = train_model(
    node, "Vanilla NeuralODE", Xoshiro(0), u0, target_points; node_test=node_test)

## 2. Hamiltonian Neural ODE
hnode = NeuralHamiltonianODE(
    hnn_model, Float32.(prob.tspan), Tsit5(); abstol=1e-3, reltol=1e-3,
    saveat=tsteps, sensealg=InterpolatingAdjoint(; autojacvec=ReverseDiffVJP(true)))
hnode_test = NeuralHamiltonianODE(
    hnn_model, target_tspan, Tsit5(); abstol=1e-6, reltol=1e-3)
ps_hnode = train_model(
    hnode, "Hamiltonian NeuralODE", Xoshiro(0), u0, target_points; node_test=hnode_test)

## 3. Stabilized
snode = StabilizedNeuralODE(
    model, g, 1.0f0, Float32.(prob.tspan), Tsit5(); manifold_jacobian=g_jac,
    sensealg=InterpolatingAdjoint(; autojacvec=ReverseDiffVJP(true)),
    abstol=1e-3, reltol=1e-3)
snode_test = StabilizedNeuralODE(
    model, g, 1.0f0, target_tspan, Tsit5(); abstol=1e-6, reltol=1e-3)
ps_snode = train_model(
    snode, "Stabilized NeuralODE", Xoshiro(0), u0, target_points; node_test=snode_test)

## 4. Manifold Projected Neural ODE -- 460s
mnode = ManifoldProjectedNeuralODE(
    model, g, Float32.(prob.tspan), Tsit5(); abstol=1e-3, reltol=1e-3,
    saveat=tsteps, sensealg=InterpolatingAdjoint(; autojacvec=ReverseDiffVJP(true)),
    manifold_jacobian=g_jac, verbose=true, projection_kwargs=(; abstol=1e-5, reltol=1e-5))
mnode_test = ManifoldProjectedNeuralODE(
    model, g, target_tspan, Tsit5(); abstol=1e-6, reltol=1e-3,
    projection_kwargs=(; abstol=1e-5, reltol=1e-5))
ps_mnode = train_model(mnode, "Manifold Projected NeuralODE", Xoshiro(0),
    u0, target_points; node_test=mnode_test)

## 4. Manifold Projected Neural ODE -- V2
mnode2 = ManifoldProjectedNeuralODE(model, g, Float32.(prob.tspan),
    Tsit5(); abstol=1e-3, reltol=1e-3,
    saveat=tsteps, sensealg=InterpolatingAdjoint(; autojacvec=ReverseDiffVJP(true)),
    manifold_jacobian=g_jac,
    projection_alg=ManifoldNeuralODEs.RobustManifoldProjection{false}, verbose=true,
    projection_kwargs=(; abstol=1e-5, reltol=1e-5))
mnode2_test = ManifoldProjectedNeuralODE(
    model, g, target_tspan, Tsit5(); abstol=1e-6, reltol=1e-3,
    projection_kwargs=(; abstol=1e-5, reltol=1e-5))
ps_mnode2 = train_model(mnode2, "Manifold Projected NeuralODE", Xoshiro(0),
    u0, target_points; node_test=mnode2_test)
