using BatchedRoutines, Lux, ManifoldNeuralODEs, Random, SciMLSensitivity, StableRNGs,
      ManifoldNeuralODEsExperiments, OrdinaryDiffEq
using SimpleChains: static

rng = StableRNG(0)

# Define the problem
u0_1 = rand(1, 32)
u0_2 = sqrt.(2 .- u0_1 .^ 2)
u0 = vcat(u0_1, u0_2)

f(u, p, t) = vcat(u[2:2, :], -u[1:1, :])

g(u, t) = reshape(u[1, :] .^ 2 .+ u[2, :] .^ 2 .- 2, 1, :)

g_jac(u, t) = reshape(2 .* u, 1, size(u)...)

cb = SimpleManifoldProjection(g; save=false, abstol=1e-6, reltol=1e-3)

prob = ODEProblem(f, u0, (0.0, 7.0))
sol_true = solve(prob, Vern7(); callback=cb, saveat=0.1)

tsteps = sol_true.t
target_points = sol_true(tsteps).u
target_tspan = (0.0, 100.0)

plot_trajectory(
    tsteps, sol_true, "Ground Truth"; N=4, training_data=(target_points, tsteps))

n_hidden = 6
hidden_dims = 32

model = Chain(Dense(2 => hidden_dims, tanh),
    [Dense(hidden_dims, hidden_dims, tanh) for _ in 1:(n_hidden - 1)]...,
    Dense(hidden_dims => 2))

smodel = ToSimpleChainsAdaptor((static(2),), true)(model)

hnn_model = Chain(Dense(2 => hidden_dims, tanh),
    [Dense(hidden_dims, hidden_dims, tanh) for _ in 1:(n_hidden - 1)]...,
    Dense(hidden_dims => 1))

## 1. Vanilla Neural ODE -- 433s
node = NeuralODE(smodel, prob.tspan, Tsit5(); abstol=1e-3, reltol=1e-3, saveat=tsteps,
    sensealg=InterpolatingAdjoint(; autojacvec=ReverseDiffVJP(true)))
node_test = NeuralODE(smodel, target_tspan, Tsit5(); abstol=1e-6, reltol=1e-3)

trained_node = train_model(
    node, Xoshiro(0), u0, target_points, tsteps; model_test=node_test,
    test_tsteps=first(target_tspan):0.01:last(target_tspan),
    name="Vanilla NODE", single_shooting_threshold=1e-7, print_freq=50)

## 2. Hamiltonian Neural ODE
hnode = NeuralHamiltonianODE(
    hnn_model, prob.tspan, Tsit5(); abstol=1e-3, reltol=1e-3, saveat=tsteps,
    sensealg=InterpolatingAdjoint(; autojacvec=ReverseDiffVJP(true)))
hnode_test = NeuralHamiltonianODE(
    hnn_model, target_tspan, Tsit5(); abstol=1e-6, reltol=1e-3)

trained_hnode = train_model(
    hnode, Xoshiro(0), u0, target_points, tsteps; model_test=hnode_test,
    test_tsteps=first(target_tspan):0.01:last(target_tspan),
    name="Hamiltonian NODE", single_shooting_threshold=1e-7, print_freq=50)

## 3. Stabilized
snode = StabilizedNeuralODE(smodel, g, 1.0, prob.tspan, Tsit5(); manifold_jacobian=g_jac,
    sensealg=InterpolatingAdjoint(; autojacvec=ReverseDiffVJP(true)),
    abstol=1e-3, reltol=1e-3)
snode_test = StabilizedNeuralODE(
    smodel, g, 1.0, target_tspan, Tsit5(); abstol=1e-6, reltol=1e-3)

trained_snode = train_model(
    snode, Xoshiro(0), u0, target_points, tsteps; model_test=snode_test,
    test_tsteps=first(target_tspan):0.01:last(target_tspan),
    name="Stabilized NODE", single_shooting_threshold=1e-7, print_freq=50)

## 4. Manifold Projected Neural ODE -- 460s
mnode = ManifoldProjectedNeuralODE(
    smodel, g, prob.tspan, Tsit5(); abstol=1e-3, reltol=1e-3, saveat=tsteps,
    sensealg=InterpolatingAdjoint(; autojacvec=ReverseDiffVJP(true)),
    manifold_jacobian=g_jac, verbose=true, projection_kwargs=(; abstol=1e-5, reltol=1e-5))
mnode_test = ManifoldProjectedNeuralODE(
    smodel, g, target_tspan, Tsit5(); abstol=1e-6, reltol=1e-3,
    projection_kwargs=(; abstol=1e-5, reltol=1e-5))

trained_mnode = train_model(
    mnode, Xoshiro(0), u0, target_points, tsteps; model_test=mnode_test,
    test_tsteps=first(target_tspan):0.01:last(target_tspan),
    name="Manifold Projected NODE", single_shooting_threshold=1e-7, print_freq=50)

## 4. Manifold Projected Neural ODE -- V2
# mnode2 = ManifoldProjectedNeuralODE(model, g, prob.tspan,
#     Tsit5(); abstol=1e-3, reltol=1e-3, saveat=tsteps,
#     sensealg=InterpolatingAdjoint(; autojacvec=ReverseDiffVJP(true)),
#     manifold_jacobian=g_jac,
#     projection_alg=ManifoldNeuralODEs.RobustManifoldProjection{false},
#     verbose=true, projection_kwargs=(; abstol=1e-5, reltol=1e-5))
# mnode2_test = ManifoldProjectedNeuralODE(
#     model, g, target_tspan, Tsit5(); abstol=1e-6, reltol=1e-3,
#     projection_kwargs=(; abstol=1e-5, reltol=1e-5))

# trained_mnode2 = train_model(
#     mnode2, Xoshiro(0), u0, target_points, tsteps; model_test=mnode2_test,
#     test_tsteps=first(target_tspan):0.01:last(target_tspan),
#     name="Manifold Projected NODE V2", single_shooting_threshold=1e-7, print_freq=50)