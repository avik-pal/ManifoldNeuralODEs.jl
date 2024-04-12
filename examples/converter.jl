using BatchedRoutines, Lux, ManifoldNeuralODEs, Random, SciMLSensitivity, StableRNGs,
      ManifoldNeuralODEsExperiments, OrdinaryDiffEq, ParameterSchedulers, Optimisers, Optim
using ArrayInterface: aos_to_soa
using SimpleChains: static
using LineSearches: BackTracking
using Lux.Experimental: @compact

problem_setup = ProblemSetup(DCDCConverter, 1234, Float64, 40)

constraints = ManifoldNeuralODEsExperiments.constraints(problem_setup.system)
constraints_jacobian = ManifoldNeuralODEsExperiments.constraints_jacobian(problem_setup.system)

cb_ground_truth = SimpleManifoldProjection(
    (u, t) -> constraints(u, t) .- constraints(problem_setup.u0, 0.0);
    save=false, abstol=1e-12, reltol=1e-12)
prob_ground_truth = ODEProblem(
    problem_setup.system, problem_setup.u0, problem_setup.tspan, problem_setup.p)
sol_ground_truth = solve(prob_ground_truth, Vern9(); saveat=problem_setup.Δt,
    tstops=problem_setup.Δt, abstol=1e-8, reltol=1e-8, callback=cb_ground_truth)

tsteps = first(problem_setup.tspan):(problem_setup.Δt):last(problem_setup.tspan)
target_points = sol_ground_truth(tsteps).u
target_tspan = problem_setup.tspan_target
test_tsteps = first(target_tspan):(problem_setup.Δt):last(target_tspan)

sol_full_trajectory = solve(
    remake(prob_ground_truth; tspan=target_tspan), Vern9(); tstops=test_tsteps,
    saveat=test_tsteps, callback=cb_ground_truth, abstol=1e-12, reltol=1e-12)

plot_trajectory(test_tsteps, sol_full_trajectory, "Ground Truth"; N=1,
    training_data=(target_points, tsteps), constraints, train_end=last(tsteps))

# Implement our neural network model
n_hidden = 2
hidden_dims = 64

model_part = Chain(Dense(4 => hidden_dims, gelu),
    [Dense(hidden_dims, hidden_dims, gelu) for _ in 1:(n_hidden - 1)]...,
    Dense(hidden_dims => 3))

smodel_part = ToSimpleChainsAdaptor((static(model_part[1].in_dims),), true)(model_part)

model = @compact(; smodel_part, period=problem_setup.system.period,
    μ=problem_setup.system.μ, dispatch=:TDConverter) do u::ManifoldNeuralODEs.ArrayAndTime
    T = eltype(u.array)
    s = T((u.time % period) / period ≥ μ)
    sf = aos_to_soa(ManifoldNeuralODEs.fill_like(u.array, s, (1, size(u.array, 2))))
    return smodel_part(vcat(sf, u.array))
end

function Lux.apply(layer::Lux.Experimental.CompactLuxLayer{:TDConverter},
        x::ManifoldNeuralODEs.ArrayAndTime, ps, st::NamedTuple)
    y, st = layer(x, ps, st)
    return ManifoldNeuralODEs.ArrayAndTime(y, x.time), st
end

# Config
start_lr = 1.0e-3
end_lr = 1.0e-5
total_epochs1 = 500
lr_sched1 = Exp(start_lr, typeof(start_lr)((end_lr / start_lr)^(1 / (total_epochs1 - 1))))

start_lr = 1.0e-3
end_lr = 1.0e-5
total_epochs2 = 1500
lr_sched2 = Exp(start_lr, typeof(start_lr)((end_lr / start_lr)^(1 / (total_epochs2 - 1))))

optimisers_scheduler = (lr_sched1, lr_sched2)
optimisers_solver = (Optimisers.AdamW(; eta=start_lr, lambda=1e-6),
    Optimisers.AdamW(; eta=start_lr, lambda=1e-6))
optim_solver = (Optim.BFGS(; initial_stepnorm=0.0001, linesearch=BackTracking()),
    Optim.BFGS(; initial_stepnorm=0.0001, linesearch=BackTracking()))
multiple_shooting_maxiters = (total_epochs1, 250)
single_shooting_maxiters = (total_epochs2, 100)

# Actual Training
## Vanilla NODE
node = NeuralODE(model, extrema(tsteps), Tsit5(); abstol=1e-3, reltol=1e-3, saveat=tsteps,
    sensealg=InterpolatingAdjoint(; autojacvec=ReverseDiffVJP(true)))
node_test = NeuralODE(
    model, target_tspan, Vern7(); abstol=1e-6, reltol=1e-6, tstops=test_tsteps)

trained_node = train_model(
    node, Xoshiro(0), problem_setup.u0, target_points, tsteps; model_test=node_test,
    test_tsteps, name="Vanilla NODE", single_shooting_threshold=1e-7,
    print_freq=50, optimisers_solver, optimisers_scheduler,
    single_shooting_maxiters, constraints, multiple_shooting_maxiters, n_shoots=5)

## Stabilized NODE
snode = StabilizedNeuralODE(model, constraints, 1.0, extrema(tsteps),
    Tsit5(); manifold_jacobian=constraints_jacobian, saveat=tsteps,
    sensealg=InterpolatingAdjoint(; autojacvec=ReverseDiffVJP(true)),
    abstol=1e-3, reltol=1e-3)
snode_test = StabilizedNeuralODE(
    model, constraints, 1.0, target_tspan, Vern7(); abstol=1e-6, reltol=1e-6)

trained_snode = train_model(
    snode, Xoshiro(0), problem_setup.u0, target_points, tsteps; model_test=snode_test,
    test_tsteps, name="Stabilized NODE", single_shooting_threshold=1e-7,
    print_freq=50, optimisers_solver, optimisers_scheduler,
    single_shooting_maxiters, constraints, multiple_shooting_maxiters, n_shoots=5)

## Manifold
mnode = ManifoldProjectedNeuralODE(
    model, constraints, extrema(tsteps), Tsit5(); abstol=1e-3, reltol=1e-3,
    saveat=tsteps, sensealg=InterpolatingAdjoint(; autojacvec=ReverseDiffVJP(true)),
    manifold_jacobian=constraints_jacobian, verbose=true,
    projection_kwargs=(; abstol=1e-6, reltol=1e-6))
mnode_test = ManifoldProjectedNeuralODE(
    model, constraints, target_tspan, Vern7(); abstol=1e-6, tstops=test_tsteps,
    reltol=1e-6, projection_kwargs=(; abstol=1e-6, reltol=1e-6))

trained_mnode = train_model(
    mnode, Xoshiro(0), problem_setup.u0, target_points, tsteps; model_test=mnode_test,
    test_tsteps, name="Manifold Projected NODE", single_shooting_threshold=1e-7,
    print_freq=50, optimisers_solver, optimisers_scheduler,
    single_shooting_maxiters, constraints, multiple_shooting_maxiters, n_shoots=5)
