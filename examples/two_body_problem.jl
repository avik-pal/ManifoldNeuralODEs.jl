using BatchedRoutines, Lux, ManifoldNeuralODEs, Random, SciMLSensitivity, StableRNGs,
      ManifoldNeuralODEsExperiments, OrdinaryDiffEq, ParameterSchedulers, Optimisers, Optim
using SimpleChains: static
using LineSearches: BackTracking

rng = StableRNG(0)

# Two Body Problem
function two_body_dynamics(u::AbstractMatrix, p, t)
    q1, q2, p1, p2 = eachrow(u)
    return stack(
        (p1, p2, -q1 ./ (q1 .^ 2 .+ q2 .^ 2) .^ (3 / 2),
            -q2 ./ (q1 .^ 2 .+ q2 .^ 2) .^ (3 / 2));
        dims=1)
end

function hamiltonian(u::AbstractMatrix{T}) where {T}
    q1, q2, p1, p2 = eachrow(u)
    return @. T(1 // 2) * (p1^2 + p2^2) - T(1) / sqrt(q1^2 + q2^2)
end

function initial_conditions(N::Int, ::Type{T}=Float32) where {T}
    e = (1 // 2) .+ (rand(rng, T, N) ./ 5)  # eccentricity drawn from [0.5, 0.7]
    return (stack((1 .- e, zeros(T, N), zeros(T, N), sqrt.((1 .+ e) ./ (1 .- e))); dims=1))
end

function constraints(u, t)
    q1, q2, p1, p2 = eachrow(u)
    return reshape(q1 .* p2 .- q2 .* p1, 1, :)
end

function constraints_jacobian(u, t)
    q1, q2, p1, p2 = eachrow(u)
    return reshape(stack((p2, -p1, -q2, q1); dims=1), 1, 4, :)
end

u0_train_generator = initial_conditions(40, Float64)  # For High Accuracy
u0_train = u0_train_generator
H₀ = hamiltonian(u0_train_generator)
period = maximum(@. 2π * (2 * abs(H₀))^(-3 / 2))  # We want one full period for each trajectory
tsteps = collect(0.0:0.1:(2period))
last(tsteps) < period && push!(tsteps, period)

# Generate Training Data
cb_generator = SimpleManifoldProjection(
    (u, t) -> constraints(u, t) .- constraints(u0_train_generator, 0.0);
    save=false, abstol=1e-12, reltol=1e-12)
prob_generator = ODEProblem(two_body_dynamics, u0_train_generator, extrema(tsteps))
sol_train_high_accuracy = solve(
    prob_generator, Vern9(); callback=cb_generator, saveat=tsteps, tstops=tsteps)

target_points = sol_train_high_accuracy(tsteps).u
target_tspan = (0.0, 100)
test_tsteps = first(target_tspan):0.1:last(target_tspan)

sol_train_high_accuracy2 = solve(remake(prob_generator; tspan=target_tspan), Vern9();
    tstops=test_tsteps, saveat=test_tsteps, callback=cb_generator)

plot_trajectory(test_tsteps, sol_train_high_accuracy2, "Ground Truth"; N=12,
    training_data=(target_points, tsteps), constraints, train_end=last(tsteps))

n_hidden = 3
hidden_dims = 128

model = Chain(Dense(4 => hidden_dims, tanh),
    [Dense(hidden_dims, hidden_dims, tanh) for _ in 1:(n_hidden - 1)]...,
    Dense(hidden_dims => 4))

smodel = ToSimpleChainsAdaptor((static(4),), true)(model)

hnn_model = Chain(Dense(4 => hidden_dims, tanh),
    [Dense(hidden_dims, hidden_dims, tanh) for _ in 1:(n_hidden - 1)]...,
    Dense(hidden_dims => 1))

start_lr = 1.0f-3
end_lr = 1.0f-5
total_epochs = 1500
lr_sched = Exp(start_lr, typeof(start_lr)((end_lr / start_lr)^(1 / (total_epochs - 1))))

optimisers_scheduler = (lr_sched, nothing)
optimisers_solver = (Optimisers.Adam(start_lr), Optimisers.Adam(1e-5))
optim_solver = (
    Optim.LBFGS(; linesearch=BackTracking()), Optim.LBFGS(; linesearch=BackTracking()))
multiple_shooting_maxiters = (total_epochs, 50)
single_shooting_maxiters = (total_epochs, 100)

## 1. Vanilla Neural ODE -- 1660s
node = NeuralODE(model, extrema(tsteps), Tsit5(); abstol=1e-3, reltol=1e-3, saveat=tsteps,
    sensealg=InterpolatingAdjoint(; autojacvec=ReverseDiffVJP(true)))
node_test = NeuralODE(
    model, target_tspan, Vern7(); abstol=1e-6, reltol=1e-6, tstops=test_tsteps)

trained_node = train_model(
    node, Xoshiro(0), u0_train, target_points, tsteps; model_test=node_test,
    test_tsteps, name="Vanilla NODE", single_shooting_threshold=1e-7, print_freq=50,
    optimisers_solver, optimisers_scheduler, single_shooting_maxiters,
    constraints, multiple_shooting_maxiters, n_shoots=4)

## 2. Hamiltonian Neural ODE

## 3. Stabilized
snode = StabilizedNeuralODE(model, constraints, 1.0, extrema(tsteps),
    Tsit5(); manifold_jacobian=constraints_jacobian, saveat=tsteps,
    sensealg=InterpolatingAdjoint(; autojacvec=ReverseDiffVJP(true)),
    abstol=1e-3, reltol=1e-3)
snode_test = StabilizedNeuralODE(
    model, constraints, 1.0, target_tspan, Vern7(); abstol=1e-6, reltol=1e-6)

trained_snode = train_model(
    snode, Xoshiro(0), u0_train, target_points, tsteps; model_test=snode_test,
    test_tsteps, name="Stabilized NODE", single_shooting_threshold=1e-7,
    print_freq=50, optimisers_solver, optimisers_scheduler,
    single_shooting_maxiters, constraints, multiple_shooting_maxiters)

## 4. Manifold Projected Neural ODE
mnode = ManifoldProjectedNeuralODE(
    smodel, constraints, extrema(tsteps), Tsit5(); abstol=1e-3, reltol=1e-3,
    saveat=tsteps, sensealg=InterpolatingAdjoint(; autojacvec=ReverseDiffVJP(true)),
    manifold_jacobian=constraints_jacobian, verbose=true,
    projection_kwargs=(; abstol=1e-5, reltol=1e-5))
mnode_test = ManifoldProjectedNeuralODE(
    smodel, constraints, target_tspan, Vern7(); abstol=1e-6, tstops=test_tsteps,
    reltol=1e-6, projection_kwargs=(; abstol=1e-6, reltol=1e-6))

trained_mnode = train_model(
    mnode, Xoshiro(0), u0_train, target_points, tsteps; model_test=mnode_test,
    test_tsteps, name="Manifold Projected NODE", single_shooting_threshold=1e-7,
    print_freq=50, optimisers_solver, optimisers_scheduler, optim_solver,
    single_shooting_maxiters, constraints, multiple_shooting_maxiters, n_shoots=10)
