using ADTypes, OrdinaryDiffEq, ManifoldNeuralODEs, NonlinearSolve, Test

u0 = ones(2, 32)

f(u, p, t) = vcat(u[2:2, :], -u[1:1, :])

g(u, p, t) = reshape(u[1, :] .^ 2 .+ u[2, :] .^ 2 .- 2, 1, :)

# Use a stabilization term
f_stablized = StabilizedODEFunction(f, g, 100.0; jacobian_ad=AutoForwardDiff(; chunksize=2))
prob_stabilized = ODEProblem(f_stablized, u0, (0.0, 100.0))
sol = solve(prob_stabilized, Vern7())

@benchmark solve(prob_stabilized, Vern7())

# Use a projection
cb = BatchedManifoldProjection(g; nlsolve=SimpleGaussNewton(), abstol=1e-6, reltol=1e-3)

prob = ODEProblem(f, u0, (0.0, 100.0))
sol = solve(prob, Vern7(); callback=cb)

@benchmark solve(prob, Vern7(); callback=cb)

@benchmark solve(prob, Vern7(); callback=cb)
