using ADTypes, CairoMakie, OrdinaryDiffEq, LinearAlgebra, ManifoldNeuralODEs,
      NonlinearSolve, SciMLSensitivity, Lux, Random, Optimisers, Zygote, Test,
      ComponentArrays, FastClosures, ForwardDiff, FiniteDiff
using Optimization, OptimizationOptimisers, OptimizationOptimJL

u0_1 = rand(Float32, 1, 1)
p = [5.0f0]
u0_2 = sqrt.(p .- u0_1 .^ 2)
u0 = vcat(u0_1, u0_2)

f(u, p, t) = vcat(u[2:2, :], -u[1:1, :])

g(u, p, t) = reshape(u[1, :] .^ 2 .+ u[2, :] .^ 2 .- p, 1, :)

g_jac(u, p, t) = reshape(2 .* u, 1, size(u)...)

cb = BatchedManifoldProjection(g; nlsolve=SimpleGaussNewton(), abstol=1e-6, reltol=1e-3)
prob = ODEProblem(f, u0, (0.0f0, 10.0f0), p)
sol_true_temp = solve(
    prob, Vern9(); callback=cb, save_everystep=false, save_end=false, saveat=0.1)
ts = 0.0f0:0.1f0:10.0f0
sol_target = sol_true_temp(ts)

plot(sol_true)

p_init = [3.0f0]

loss_function = @closure (p) -> begin
    cb = BatchedManifoldProjection(g; save=false, nlsolve=SimpleGaussNewton(),
        abstol=1e-6, reltol=1e-3, projection_threshold=1e-6)
    prob = ODEProblem(f, u0, (0.0f0, 10.0f0), p)
    sensealg = BacksolveAdjoint(; autojacvec=ReverseDiffVJP())
    sol = solve(prob, Vern9(); callback=cb, save_everystep=false,
        save_end=true, saveat=sol_target.t, sensealg)
    loss = 0.0f0
    for i in eachindex(sol_target.u)
        loss += mean(abs2, sol.u[i] .- sol_target.u[i])
    end
    return loss / length(sol_true.u)
end

loss_function(p_init)

Zygote.gradient(loss_function, p_init)

ForwardDiff.gradient(loss_function, p_init)
