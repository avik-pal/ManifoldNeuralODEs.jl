using ADTypes, CairoMakie, OrdinaryDiffEq, LinearAlgebra, ManifoldNeuralODEs,
      NonlinearSolve, SciMLSensitivity, Lux, Random, Optimisers, Zygote, Test,
      ComponentArrays, ForwardDiff, FastClosures

H(q, p) = norm(p)^2 / 2 - inv(norm(q))
L(q, p) = q[1] * p[2] - p[1] * q[2]

pdot(p, q, params, t) = ForwardDiff.gradient(q -> -H(q, p), q)
qdot(p, q, params, t) = ForwardDiff.gradient(p -> H(q, p), p)

u0 = reshape([0.4, 0.0, 0.0, 2.0], :, 1)

@views function hamiltonian(u, params, t)
    q, p = u[1:2, 1], u[3:4, 1]
    return reshape(vcat(qdot(p, q, params, t), pdot(p, q, params, t)), :, 1)
end

const initial_first_integrals = [H(u0[1:2, 1], u0[3:4, 1]), L(u0[1:2, 1], u0[3:4, 1])]

@views function first_integrals_manifold(u, p, t)
    return vcat(initial_first_integrals[1] .- H(u[1:2, 1], u[3:4, 1]),
        initial_first_integrals[2] .- L(u[1:2, 1], u[3:4, 1]))
end

cb = BatchedManifoldProjection(g; nlsolve=SimpleGaussNewton(), abstol=1e-6, reltol=1e-3)
prob = ODEProblem(hamiltonian, u0, (0.0, 20.0))
sol_true = solve(
    prob, Vern9(); callback=cb, save_everystep=false, save_end=false, saveat=0.1)
