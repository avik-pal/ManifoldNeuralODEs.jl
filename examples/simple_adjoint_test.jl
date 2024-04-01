using ADTypes, ComponentArrays, Lux, OrdinaryDiffEq, Random, SciMLSensitivity, Zygote,
      ManifoldNeuralODEs, ForwardDiff

u0 = rand(Float32, 2, 1)

total_energy = sum(abs2, rand(Float32, 2, 1); dims=1)

dynamics(u, p, t) = vcat(u[2:2, :], -u[1:1, :])

constraints(u, p, t) = reshape(sum(abs2, u; dims=1) .- total_energy, 1, :)

constraints_jac(u, p, t) = reshape(2 .* u, 1, size(u)...)

model = Chain(
    Dense(2, 32, tanh; init_weight=identity_init), Dense(32, 2; init_weight=identity_init))

node = ManifoldProjectedNeuralODE(
    model, constraints, (0.0f0, 1.0f0), Tsit5(); saveat=[0.0f0, 1.0f0],
    jacobian_ad=AutoForwardDiff(), manifold_jacobian=constraints_jac,
    sensealg=InterpolatingAdjoint(; autojacvec=ReverseDiffVJP()), abstol=1e-3, reltol=1e-3)
ps, st = Lux.setup(Xoshiro(0), node)
ps = ComponentArray(ps)

node(u0, ps, st)

# Zygote.gradient(sum ∘ first ∘ node, u0, ps, st)

Zygote.gradient((x, ps) -> sum(abs2, first(node(x, ps, st))), u0, ps)

ForwardDiff.gradient(x -> sum(abs2, first(node(x, ps, st))), u0)

proj_alg = SingleFactorizeManifoldProjection{true}(
    constraints; jacobian_ad=AutoForwardDiff(),
    manifold_jacobian=constraints_jac, save=false)

ManifoldNeuralODEs.perform_affect!(nothing, proj_alg.affect!, u0, 0.0, nothing)

Zygote.gradient(
    x -> sum(ManifoldNeuralODEs.perform_affect!(
        nothing, proj_alg.affect!, x, 0.0f0, nothing)),
    u0)

ForwardDiff.gradient(
    x -> sum(ManifoldNeuralODEs.perform_affect!(
        nothing, proj_alg.affect!, x, 0.0f0, nothing)),
    u0)
