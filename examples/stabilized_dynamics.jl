using ADTypes, CairoMakie, OrdinaryDiffEq, LinearAlgebra, ManifoldNeuralODEs,
      NonlinearSolve, SciMLSensitivity, Lux, Random, Optimisers, Zygote, Test,
      ComponentArrays, FastClosures

u0_1 = rand(Float64, 1, 32)
u0_2 = sqrt.(2 .- u0_1 .^ 2)
u0 = vcat(u0_1, u0_2)

f(u, p, t) = vcat(u[2:2, :], -u[1:1, :])

g(u, p, t) = reshape(u[1, :] .^ 2 .+ u[2, :] .^ 2 .- 2, 1, :)

g_jac(u, p, t) = reshape(2 .* u, 1, size(u)...)

cb = BatchedManifoldProjection(g; nlsolve=SimpleGaussNewton(), abstol=1e-6, reltol=1e-3)
prob = ODEProblem(f, u0, (0.0, 5.0))
sol_true = solve(
    prob, Vern9(); callback=cb, save_everystep=false, save_end=false, saveat=0.1)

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

const model = Chain(
    Dense(2 => 32, tanh), Dense(32 => 32, tanh), Dense(32 => 32, tanh), Dense(32 => 2))

# Vanilla Neural ODE
node = NeuralODE(model, (0.0, 5.0), Tsit5(); abstol=1e-6, reltol=1e-3, saveat=sol_true.t,
    sensealg=BacksolveAdjoint(; autojacvec=ReverseDiffVJP()))
ps_node, st_node = Lux.setup(Xoshiro(0), node)
ps_node = ComponentArray(ps_node)

opt_st = Optimisers.setup(opt, ps_node)

__f_node = @closure (ps, st) -> loss_neuralode_no_penalty(node, u0, sol_true, ps, st)

loss_node = Vector{Float64}(undef, ITERATIONS)
time_node = Vector{Float64}(undef, ITERATIONS)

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
        end
    end
end

# Neural ODE with soft penalty
ps_node2, st_node2 = Lux.setup(Xoshiro(0), node)
ps_node2 = ComponentArray(ps_node2)

opt_st = Optimisers.setup(opt, ps_node2)

__f_node_soft = @closure (ps, st) -> loss_neuralode_soft_penalty(
    node, u0, sol_true, ps, st, g, 1.0f0)

loss_node_soft = Vector{Float64}(undef, ITERATIONS)
time_node_soft = Vector{Float64}(undef, ITERATIONS)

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
        end
    end
end

# Use a stabilization term
snode = StabilizedNeuralODE(model, g, 1.0f0, (0.0, 5.0), Tsit5(); abstol=1e-6, reltol=1e-3,
    saveat=sol_true.t, sensealg=BacksolveAdjoint(; autojacvec=ReverseDiffVJP()),
    manifold_jacobian=g_jac, jacobian_ad=AutoForwardDiff(; chunksize=2))
ps_snode, st_snode = Lux.setup(Xoshiro(0), snode)
ps_snode = ComponentArray(ps_snode)

opt_st = Optimisers.setup(opt, ps_snode)

__f_snode = @closure (ps, st) -> loss_neuralode_no_penalty(snode, u0, sol_true, ps, st)

loss_snode = Vector{Float64}(undef, ITERATIONS)
time_snode = Vector{Float64}(undef, ITERATIONS)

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
        end
    end
end

# Use manifold projection using nonlinear solvers
mnode = ManifoldProjectedNeuralODE(model, g, (0.0, 5.0), Tsit5(); abstol=1e-6, reltol=1e-3,
    saveat=sol_true.t, sensealg=BacksolveAdjoint(; autojacvec=ReverseDiffVJP()),
    manifold_jacobian=g_jac, jacobian_ad=AutoForwardDiff(; chunksize=2))
ps_mnode, st_mnode = Lux.setup(Xoshiro(0), mnode)
ps_mnode = ComponentArray(ps_mnode)

opt_st = Optimisers.setup(opt, ps_mnode)

__f_mnode = @closure (ps, st) -> loss_neuralode_no_penalty(mnode, u0, sol_true, ps, st)

loss_mnode = Vector{Float64}(undef, ITERATIONS)
time_mnode = Vector{Float64}(undef, ITERATIONS)

begin
    time_elapsed = 0.0
    for i in 1:ITERATIONS
        start_time = time()
        loss, grads = Zygote.withgradient(__f_mnode, ps_mnode, st_mnode)
        gs, _ = grads
        Optimisers.update!(opt_st, ps_mnode, gs)
        loss_mnode[i] = loss
        time_elapsed += time() - start_time
        time_mnode[i] = time_elapsed

        if i % 10 == 0
            println("[Manifold Projected NeuralODE] Iteration: ", i,
                " | Time Elapsed: ", time_elapsed, " | Loss: ", loss)
        end
    end
end
