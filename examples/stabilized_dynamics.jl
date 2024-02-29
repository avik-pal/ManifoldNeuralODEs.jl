using ADTypes, CairoMakie, OrdinaryDiffEq, LinearAlgebra, ManifoldNeuralODEs,
      NonlinearSolve, SciMLSensitivity, Lux, Random, Optimisers, Zygote, Test,
      ComponentArrays, FastClosures, ForwardDiff, FiniteDiff
using Optimization, OptimizationOptimisers, OptimizationOptimJL

u0_1 = rand(Float32, 1, 32)
u0_2 = sqrt.(2 .- u0_1 .^ 2)
u0 = vcat(u0_1, u0_2)

f(u, p, t) = vcat(u[2:2, :], -u[1:1, :])

g(u, p, t) = reshape(u[1, :] .^ 2 .+ u[2, :] .^ 2 .- 2, 1, :)

g_jac(u, p, t) = reshape(2 .* u, 1, size(u)...)

cb = BatchedManifoldProjection(
    g; nlsolve=SimpleGaussNewton(), save=false, abstol=1e-6, reltol=1e-3)
prob = ODEProblem(f, u0, (0.0f0, 5.0f0))
sol_true = solve(prob, Vern9(); callback=cb, saveat=0.01)

sol_true_2 = solve(remake(prob; tspan=(0.0f0, 50.0f0)), Vern9(); callback=cb)

plot(sol_true_2)

function plot_trajectory(
        pred_trajectory, title; ts=0.0:0.01:50.0, true_trajectory=sol_true_2)
    fig = Figure(; size=(550 * (2 - (true_trajectory === nothing)), 400))
    ax = Axis3(fig[1, 1]; xlabel="x", ylabel="y", zlabel="t")
    pred_trajectory = pred_trajectory(ts)
    lines!(ax, pred_trajectory[1, :], pred_trajectory[2, :], pred_trajectory.t; color=:blue)
    ax.title = "Predicted Trajectory"
    if true_trajectory !== nothing
        ax = Axis3(fig[1, 2]; xlabel="x", ylabel="y", zlabel="t")
        true_trajectory = true_trajectory(ts)
        lines!(
            ax, true_trajectory[1, :], true_trajectory[2, :], true_trajectory.t; color=:red)
        ax.title = "True Trajectory"
    end
    fig[0, :] = Label(fig, title; font=:bold, fontsize=20, tellwidth=false)
    fig
end

# plot_trajectory(sol_true_2, "Ground Truth"; true_trajectory=nothing)

# CONFIG
function loss_neuralode_no_penalty(model, u0, target, ps, st)
    sol = first(model(u0, ps, st))

    loss = 0.0f0
    for i in eachindex(sol_true.u)
        loss += mean(abs2, sol.u[i] .- target.u[i])
    end
    return loss / length(sol_true.u)
end

function loss_neuralode_soft_penalty(model, u0, target, ps, st, g, λ)
    sol = first(model(u0, ps, st))
    l1 = 0.0f0
    for i in eachindex(sol_true.u)
        l1 += mean(abs2, sol.u[i] .- target.u[i])
    end
    l1 /= length(sol_true.u)
    l2 = λ * mean(abs2, mean.(g.(sol.u, nothing, sol.t)))
    return l1 + λ * l2, l1, l2
end

model = Chain(
    Dense(2 => 16, tanh), Dense(16 => 16, tanh), Dense(16 => 16, tanh), Dense(16 => 2))

# Vanilla Neural ODE
node = NeuralODE(model, prob.tspan, Tsit5(); abstol=1e-6, reltol=1e-3, saveat=sol_true.t,
    sensealg=BacksolveAdjoint(; autojacvec=ReverseDiffVJP()))
ps_node, st_node = Lux.setup(Xoshiro(0), node)
ps_node = ComponentArray(ps_node)

__opt_node = @closure (ps, _) -> begin
    loss_neuralode_no_penalty(node, u0, sol_true, ps, st_node)
end

opt_f = OptimizationFunction(__opt_node, AutoZygote())
opt_prob = OptimizationProblem(opt_f, ps_node, nothing)

node_test = NeuralODE(model, (0.0f0, 50.0f0), Tsit5(); abstol=1e-6, reltol=1e-3)

begin
    i_node = 0
    node_cb = (ps, loss) -> begin
        global i_node, start_time_node
        t1 = time()
        i_node += 1
        if i_node % 10 == 0
            println("[Vanilla NeuralODE] Iteration: ", i_node, " | Loss: ",
                loss, " | Time Elapsed: ", time() - start_time_node)
            sol = first(node_test(u0, ps.u, st_node))
            display(plot_trajectory(sol, "Simple NeuralODE"))
        end
        start_time_node -= time() - t1
        return false
    end

    start_time_node = time()
    res = solve(opt_prob, Optimisers.Adam(0.001f0); callback=node_cb, maxiters=1000)

    opt_prob2 = remake(opt_prob; u0=res.u)
    res2 = solve(opt_prob2, LBFGS(); callback=node_cb, maxiters=100, allow_f_increases=true)
end

node_test_final = NeuralODE(model, (0.0f0, 100.0f0), Tsit5(); abstol=1e-6, reltol=1e-3,
    sensealg=BacksolveAdjoint(; autojacvec=ReverseDiffVJP()))

node_final_ps = res2.u

sol_node = first(node_test_final(u0, node_final_ps, st_node))

fig = plot_trajectory(
    sol_node, "Simple NeuralODE"; ts=0.0:0.01:100.0, true_trajectory=nothing)
save("simple_neuralode.svg", fig)

# Neural ODE with soft penalty
ps_node2, st_node2 = Lux.setup(Xoshiro(0), node)
ps_node2 = ComponentArray(ps_node2)

__opt_node2 = @closure (ps, _) -> begin
    loss_neuralode_soft_penalty(node, u0, sol_true, ps, st_node2, g, 1.0f0)
end

opt_f2 = OptimizationFunction(__opt_node2, AutoZygote())
opt_prob2 = OptimizationProblem(opt_f2, ps_node2, nothing)

node_test2 = NeuralODE(model, (0.0f0, 50.0f0), Tsit5(); abstol=1e-6, reltol=1e-3)

begin
    i_node2 = 0
    node_cb2 = (ps, loss_total, loss, l2) -> begin
        global i_node2, start_time_node2
        t1 = time()
        i_node2 += 1
        if i_node2 % 10 == 0
            println("[Vanilla NeuralODE with Soft Penalty] Iteration: ",
                i_node2, " | Loss: ", loss, " | Penalty Loss: ",
                l2, " | Time Elapsed: ", time() - start_time_node2)
            sol = first(node_test2(u0, ps.u, st_node2))
            display(plot_trajectory(sol, "Simple NeuralODE with Soft Penalty"))
        end
        start_time_node -= time() - t1
    end

    start_time_node2 = time()
    res = solve(opt_prob2, Optimisers.Adam(0.001f0); callback=node_cb2, maxiters=1000)

    opt_prob3 = remake(opt_prob2; u0=res.u)
    res2 = solve(
        opt_prob3, LBFGS(); callback=node_cb2, maxiters=100, allow_f_increases=true)
end

node_test_final2 = NeuralODE(model, (0.0f0, 100.0f0), Tsit5(); abstol=1e-6, reltol=1e-3,
    sensealg=BacksolveAdjoint(; autojacvec=ReverseDiffVJP()))

node_final_ps2 = res2.u

sol_node2 = first(node_test_final2(u0, node_final_ps2, st_mnode))

fig = plot_trajectory(sol_node2, "Simple NeuralODE with Soft Penalty";
    ts=0.0:0.01:100.0, true_trajectory=nothing)
save("simple_neuralode_soft_penalty.svg", fig)

# Use a stabilization term
snode = StabilizedNeuralODE(model, g, 1.0f0, prob.tspan, Tsit5(); abstol=1e-6, reltol=1e-3,
    saveat=sol_true.t, sensealg=BacksolveAdjoint(; autojacvec=ReverseDiffVJP()),
    manifold_jacobian=g_jac, jacobian_ad=AutoForwardDiff(; chunksize=2))
ps_snode, st_snode = Lux.setup(Xoshiro(0), snode)
ps_snode = ComponentArray(ps_snode)

__opt_snode = @closure (ps, _) -> begin
    loss_neuralode_no_penalty(snode, u0, sol_true, ps, st_snode)
end

opt_f = OptimizationFunction(__opt_snode, AutoZygote())

opt_prob = OptimizationProblem(opt_f, ps_snode, nothing)

snode_test = StabilizedNeuralODE(
    model, g, 1.0f0, (0.0f0, 50.0f0), Tsit5(); abstol=1e-6, reltol=1e-3,
    manifold_jacobian=g_jac, jacobian_ad=AutoForwardDiff(; chunksize=2))

begin
    i_snode = 0
    snode_cb = (ps, loss) -> begin
        global i_snode, start_time_snode
        t1 = time()
        i_snode += 1
        if i_snode % 10 == 0
            println("[Stabilized NeuralODE] Iteration: ", i_snode, " | Loss: ",
                loss, " | Time Elapsed: ", time() - start_time_snode)
            sol = first(snode_test(u0, ps.u, st_snode))
            display(plot_trajectory(sol, "Stabilized NeuralODE"))
        end
        start_time_snode -= time() - t1
        return false
    end

    start_time_snode = time()
    res = solve(opt_prob, Optimisers.Adam(0.001f0); callback=snode_cb, maxiters=1000)

    opt_prob2 = remake(opt_prob; u0=res.u)
    res2 = solve(
        opt_prob2, LBFGS(); callback=snode_cb, maxiters=100, allow_f_increases=true)
end

snode_test_final = StabilizedNeuralODE(
    model, g, 1.0f0, (0.0f0, 100.0f0), Tsit5(); abstol=1e-6, reltol=1e-3,
    manifold_jacobian=g_jac, jacobian_ad=AutoForwardDiff(; chunksize=2))

sol_snode = first(snode_test_final(u0, res2.u, st_snode))

fig = plot_trajectory(
    sol_snode, "Stabilized NeuralODE"; ts=0.0:0.01:100.0, true_trajectory=nothing)

save("stabilized_neuralode.svg", fig)

# Use manifold projection using nonlinear solvers
mnode = ManifoldProjectedNeuralODE(
    model, g, prob.tspan, Tsit5(); abstol=1e-6, reltol=1e-3, saveat=sol_true.t,
    sensealg=BacksolveAdjoint(; autojacvec=ReverseDiffVJP()),
    manifold_jacobian=g_jac, jacobian_ad=AutoForwardDiff(; chunksize=2),
    callback_kwargs=(; projection_threshold=1e-6))
ps_mnode, st_mnode = Lux.setup(Xoshiro(0), mnode)
ps_mnode = ComponentArray(ps_mnode)

__opt_mnode = @closure (ps, _) -> begin
    loss_neuralode_no_penalty(mnode, u0, sol_true, ps, st_mnode)
end

opt_f = OptimizationFunction(__opt_mnode, AutoZygote())
opt_prob = OptimizationProblem(opt_f, ps_mnode, nothing)

mnode_test = ManifoldProjectedNeuralODE(
    model, g, (0.0f0, 50.0f0), Tsit5(); abstol=1e-6, reltol=1e-3,
    manifold_jacobian=g_jac, jacobian_ad=AutoForwardDiff(; chunksize=2))

begin
    i_mnode = 0
    mnode_cb = (ps, loss) -> begin
        global i_mnode, start_time_mnode
        t1 = time()
        i_mnode += 1
        if i_mnode % 10 == 0
            println("[Manifold Projected NeuralODE] Iteration: ", i_mnode,
                " | Loss: ", loss, " | Time Elapsed: ", time() - start_time_mnode)
            sol = first(mnode_test(u0, ps.u, st_mnode))
            display(plot_trajectory(sol, "Manifold Projected NeuralODE"))
        end
        start_time_mnode -= time() - t1
        return false
    end

    start_time_mnode = time()
    res = solve(opt_prob, Optimisers.Adam(0.001f0); callback=mnode_cb, maxiters=1000)

    opt_prob2 = remake(opt_prob; u0=res.u)
    res2 = solve(
        opt_prob2, LBFGS(); callback=mnode_cb, maxiters=100, allow_f_increases=true)
end

mnode_test_final = ManifoldProjectedNeuralODE(
    model, g, (0.0f0, 100.0f0), Tsit5(); abstol=1e-6, reltol=1e-3,
    manifold_jacobian=g_jac, jacobian_ad=AutoForwardDiff(; chunksize=2), saveat=0.001f0)

ps_mnode_final = res2.u

sol_mnode = first(mnode_test_final(u0, ps_mnode_final, st_mnode))

fig = plot_trajectory(
    sol_mnode, "Manifold Projected NeuralODE"; ts=0.0:0.01:100.0, true_trajectory=nothing)

save("manifold_projected_neuralode.svg", fig)