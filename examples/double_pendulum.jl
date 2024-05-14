using BatchedRoutines, Lux, ManifoldNeuralODEs, Random, SciMLSensitivity, StableRNGs,
      ManifoldNeuralODEsExperiments, OrdinaryDiffEq, ParameterSchedulers, Optimisers, Optim
using SimpleChains: static
using LineSearches: BackTracking
using Lux.Experimental: @compact

problem_setup = ProblemSetup(DoublePendulum, 1234, Float64, 40)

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
