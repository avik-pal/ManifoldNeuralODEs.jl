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

cb = BatchedManifoldProjection(g; nlsolve=SimpleGaussNewton(), abstol=1e-6, reltol=1e-3)
prob = ODEProblem(f, u0, (0.0f0, 1.0f0))
sol_true = solve(
    prob, Vern9(); callback=cb, save_everystep=false, save_end=false, saveat=0.01)

sol_true_2 = solve(remake(prob; tspan=(0.0f0, 50.0f0)), Vern9(); callback=cb)

plot(sol_true_2)

# CONFIG
opt = Adam(0.001)
const ITERATIONS = 1000

function loss_neuralode_no_penalty(model, u0, target, ps, st)
    sol = first(model(u0, ps, st))
    return mean(abs2, mapreduce(.-, +, sol.u, target.u))
end

function loss_neuralode_soft_penalty(model, u0, target, ps, st, g, λ)
    sol = first(model(u0, ps, st))
    l1 = mean(abs2, mapreduce(.-, +, sol.u, target.u))
    l2 = λ * mean(abs2, mean.(g.(sol.u, nothing, sol.t)))
    return l1 + λ * l2, l1, l2
end

model = Chain(
    Dense(2 => 16, tanh), Dense(16 => 16, tanh), Dense(16 => 16, tanh), Dense(16 => 2))

# Vanilla Neural ODE
node = NeuralODE(
    model, (0.0f0, 1.0f0), Tsit5(); abstol=1e-6, reltol=1e-3, saveat=sol_true.t,
    sensealg=InterpolatingAdjoint(; autojacvec=ReverseDiffVJP()))
ps_node, st_node = Lux.setup(Xoshiro(0), node)
ps_node = ComponentArray(ps_node)

opt_st = Optimisers.setup(opt, ps_node)

__f_node = @closure (ps, st) -> loss_neuralode_no_penalty(node, u0, sol_true, ps, st)

loss_node = Vector{Float64}(undef, ITERATIONS);
time_node = Vector{Float64}(undef, ITERATIONS);

node_test = NeuralODE(model, (0.0f0, 50.0f0), Tsit5(); abstol=1e-6, reltol=1e-3)

begin
    time_elapsed = 0.0
    for i in 1:ITERATIONS
        start_time = time()
        loss, grads = Zygote.withgradient(__f_node, ps_node, st_node)
        gs, _ = grads
        Optimisers.update!(opt_st, ps_node, gs)
        loss_node[i] = loss
        time_elapsed += time() - start_time
        time_node[i] = time_elapsed

        if i % 10 == 0
            println("[Vanilla NeuralODE] Iteration: ", i,
                " | Time Elapsed: ", time_elapsed, " | Loss: ", loss)

            sol = first(node_test(u0, ps_node, st_node))
            display(plot(sol))
        end
    end
end

# Neural ODE with soft penalty
ps_node2, st_node2 = Lux.setup(Xoshiro(0), node)
ps_node2 = ComponentArray(ps_node2)

opt_st = Optimisers.setup(opt, ps_node2)

__f_node_soft = @closure (ps, st) -> loss_neuralode_soft_penalty(
    node, u0, sol_true, ps, st, g, 1.0f0)

loss_node_soft = Vector{Float64}(undef, ITERATIONS);
time_node_soft = Vector{Float64}(undef, ITERATIONS);

begin
    time_elapsed = 0.0
    for i in 1:ITERATIONS
        start_time = time()
        (loss, l1, l2), pb = Zygote.pullback(__f_node_soft, ps_node2, st_node2)
        gs, _ = pb((oneunit(loss), nothing, nothing))
        Optimisers.update!(opt_st, ps_node2, gs)
        loss_node_soft[i] = loss
        time_elapsed += time() - start_time
        time_node_soft[i] = time_elapsed

        if i % 10 == 0
            println("[Vanilla NeuralODE with Soft Penalty] Iteration: ", i,
                " | Time Elapsed: ", time_elapsed, " | Loss: ", loss)

            sol = first(node_test(u0, ps_node2, st_node2))
            display(plot(sol))
        end
    end
end

# Use a stabilization term
snode = StabilizedNeuralODE(
    model, g, 1.0f0, (0.0f0, 1.0f0), Tsit5(); abstol=1e-6, reltol=1e-3,
    saveat=sol_true.t, sensealg=InterpolatingAdjoint(; autojacvec=ReverseDiffVJP()),
    manifold_jacobian=g_jac, jacobian_ad=AutoForwardDiff(; chunksize=2))
ps_snode, st_snode = Lux.setup(Xoshiro(0), snode)
ps_snode = ComponentArray(ps_snode)

opt_st = Optimisers.setup(opt, ps_snode)

__f_snode = @closure (ps, st) -> loss_neuralode_no_penalty(snode, u0, sol_true, ps, st)

loss_snode = Vector{Float64}(undef, ITERATIONS);
time_snode = Vector{Float64}(undef, ITERATIONS);

snode_test = StabilizedNeuralODE(
    model, g, 1.0f0, (0.0f0, 50.0f0), Tsit5(); abstol=1e-6, reltol=1e-3,
    manifold_jacobian=g_jac, jacobian_ad=AutoForwardDiff(; chunksize=2))

begin
    time_elapsed = 0.0
    for i in 1:ITERATIONS
        start_time = time()
        loss, grads = Zygote.withgradient(__f_snode, ps_snode, st_snode)
        gs, _ = grads
        Optimisers.update!(opt_st, ps_snode, gs)
        loss_snode[i] = loss
        time_elapsed += time() - start_time
        time_snode[i] = time_elapsed

        if i % 10 == 0
            println("[Stabilized NeuralODE] Iteration: ", i,
                " | Time Elapsed: ", time_elapsed, " | Loss: ", loss)

            sol = first(snode_test(u0, ps_snode, st_snode))
            display(plot(sol))
        end
    end
end

# Use manifold projection using nonlinear solvers
mnode = ManifoldProjectedNeuralODE(
    model, g, (0.0f0, 1.0f0), Tsit5(); abstol=1e-6, reltol=1e-3, saveat=sol_true.t,
    sensealg=InterpolatingAdjoint(; autojacvec=ReverseDiffVJP()),
    manifold_jacobian=g_jac, jacobian_ad=AutoForwardDiff(; chunksize=2))
ps_mnode, st_mnode = Lux.setup(Xoshiro(0), mnode)
ps_mnode = ComponentArray(ps_mnode)

__opt_mnode = @closure (ps, _) -> begin
    loss_neuralode_no_penalty(mnode, u0, sol_true, ps, st_mnode)
end

opt_f = OptimizationFunction(__opt_mnode, AutoZygote())
opt_prob = OptimizationProblem(opt_f, ps_mnode, nothing)

i_mnode = 0
function mnode_callback(ps, loss)
    global i_mnode
    i_mnode += 1
    if i_mnode % 10 == 0
        println("[Manifold Projected NeuralODE] Iteration: ", i_mnode, " | Loss: ", loss)
        sol = first(mnode_test(u0, ps.u, st_mnode))
        display(plot(sol))
    end
    return false
end

res = solve(opt_prob, Adam(0.0005f0); callback=mnode_callback, maxiters=1000)

opt_prob2 = remake(opt_prob; u0=res.u)
res2 = solve(
    opt_prob2, LBFGS(); callback=mnode_callback, maxiters=100, allow_f_increases=true)

mnode_test_final = ManifoldProjectedNeuralODE(
    model, g, (0.0f0, 50.0f0), Tsit5(); abstol=1e-6, reltol=1e-3,
    manifold_jacobian=g_jac, jacobian_ad=AutoForwardDiff(; chunksize=2), saveat=0.001f0)

sol_mnode = first(mnode_test_final(u0, res2.u, st_mnode))
plot(sol_mnode)
