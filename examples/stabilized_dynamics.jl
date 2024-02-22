using ADTypes, CairoMakie, OrdinaryDiffEq, LinearAlgebra, ManifoldNeuralODEs,
      NonlinearSolve, SciMLSensitivity, Lux, Random, Optimisers, Zygote, Test,
      ComponentArrays, FastClosures

u0_1 = rand(Float64, 1, 32)
u0_2 = sqrt.(2 .- u0_1 .^ 2)
u0 = vcat(u0_1, u0_2)

f(u, p, t) = vcat(u[2:2, :], -u[1:1, :])

g(u, p, t) = reshape(u[1, :] .^ 2 .+ u[2, :] .^ 2 .- 2, 1, :)

cb = BatchedManifoldProjection(g; nlsolve=SimpleGaussNewton(), abstol=1e-6, reltol=1e-3)
prob = ODEProblem(f, u0, (0.0, 5.0))
sol_true = solve(prob, Vern9(); callback=cb, saveat=0.1)

# CONFIG
opt = Adam(0.001)
const ITERATIONS = 1000

# Vanilla Neural ODE
model = Chain(
    Dense(2 => 32, tanh), Dense(32 => 32, tanh), Dense(32 => 32, tanh), Dense(32 => 2))
node = NeuralODE(model, (0.0, 5.0), Tsit5(); abstol=1e-6, reltol=1e-3,
    saveat=sol_true.t, sensealg=GaussAdjoint(; autojacvec=ZygoteVJP()))
ps_node, st_node = Lux.setup(Xoshiro(0), node)
ps_node = ComponentArray(ps_node)

function loss_neuralode_no_penalty(model, u0, target, ps, st)
    sol = first(model(u0, ps, st))
    return mean(abs2, mapreduce(.-, +, sol.u, target.u))
end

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

# Use a stabilization term
snode = StabilizedNeuralODE(model, g, 1.0f0, (0.0, 5.0), Tsit5(); abstol=1e-6, reltol=1e-3,
    saveat=sol_true.t, sensealg=GaussAdjoint(; autojacvec=ZygoteVJP()),
    jacobian_ad=AutoForwardDiff(; chunksize=2))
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

# snode(u0, ps_snode, st_snode)

# f_stablized = StabilizedODEFunction(f, g, 1.0; jacobian_ad=AutoForwardDiff(; chunksize=2))
# prob_stabilized = ODEProblem(f_stablized, u0, (0.0, 100.0))
# sol_stabilized = solve(prob_stabilized, Vern7())

# plot(sol_stabilized)
# plot(norm.(g.(sol_stabilized.u, nothing, sol_stabilized.t)))

# @benchmark solve(prob_stabilized, Vern7())

# # Use a projection
# cb = BatchedManifoldProjection(g; nlsolve=SimpleGaussNewton(), abstol=1e-6, reltol=1e-3)

# prob = ODEProblem(f, u0, (0.0, 100.0))
# sol_projection = solve(prob, Vern7(); callback=cb)

# plot(sol_projection)
# plot(norm.(g.(sol_projection.u, nothing, sol_projection.t)))

# @benchmark solve(prob, Vern7(); callback=cb)
