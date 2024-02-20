using OrdinaryDiffEq, DiffEqCallbacks, ManifoldNeuralODEs, Test

u0 = ones(2)

f(u, p, t) = [u[2], -u[1]]

g(u, p, t) = [u[1]^2 + u[2]^2 - 2]

# Use a stabilization term
f_stablized = StabilizedODEFunction(f, g, 100.0)
prob_stabilized = ODEProblem(f_stablized, u0, (0.0, 100.0))
sol = solve(prob_stabilized, Vern7())

@benchmark solve(prob_stabilized, Vern7())

@test sol[end][1]^2 + sol[end][2]^2 ≈ 2 atol=1e-3

# Use a projection
cb = ManifoldProjection(g; isinplace = Val(false), autonomous = Val(false))
prob = ODEProblem(f, u0, (0.0, 100.0))
sol = solve(prob, Vern7(); callback = cb)

@benchmark solve(prob, Vern7(); callback = cb)