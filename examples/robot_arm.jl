using BatchedRoutines, Lux, ManifoldNeuralODEs, Random, SciMLSensitivity, StableRNGs,
      ManifoldNeuralODEsExperiments, OrdinaryDiffEq, ParameterSchedulers, Optimisers, Optim
using SimpleChains: static
using LineSearches: BackTracking
using Lux.Experimental: @compact

problem_setup = ProblemSetup(RobotArm, 1234, Float64, 40)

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

# n_hidden = 2
# hidden_dims = 128

# model_part = Chain(Dense(6 => hidden_dims, gelu),
#     [Dense(hidden_dims, hidden_dims, gelu) for _ in 1:(n_hidden - 1)]...,
#     Dense(hidden_dims => 2))

# smodel_part = ToSimpleChainsAdaptor((static(model_part[1].in_dims),), true)(model_part)

# model = @compact(; smodel_part) do u
#     q1, q2, p1, p2, us... = eachrow(u)
#     p1_dot, p2_dot = eachrow(smodel_part(u))
#     return stack((p1, p2, p1_dot, p2_dot, us...); dims=1)
# end

# hnn_model = Chain(Dense(4 => hidden_dims, gelu),
#     [Dense(hidden_dims, hidden_dims, gelu) for _ in 1:(n_hidden - 1)]...,
#     Dense(hidden_dims => 1))
