using BatchedRoutines, Lux, ManifoldNeuralODEs, Random, SciMLSensitivity, StableRNGs,
      ManifoldNeuralODEsExperiments, OrdinaryDiffEq, ParameterSchedulers, Optimisers, Optim
using SimpleChains: static
using LineSearches: BackTracking
using CairoMakie
using LinearAlgebra

# Two Body Problem
problem_setup = ProblemSetup(TwoBodyProblem, 1234, Float64, 40)

constraints = ManifoldNeuralODEsExperiments.constraints(problem_setup.system)
constraints_jacobian = ManifoldNeuralODEsExperiments.constraints_jacobian(problem_setup.system)

cb_ground_truth = SimpleManifoldProjection(
    (u, t) -> constraints(u, t) .- constraints(problem_setup.u0, 0.0);
    save=false, abstol=1e-12, reltol=1e-12)
prob_ground_truth = ODEProblem(
    problem_setup.system, problem_setup.u0, problem_setup.tspan, problem_setup.p)

tsteps = first(problem_setup.tspan):(problem_setup.Δt):last(problem_setup.tspan)

sol_ground_truth = solve(prob_ground_truth, Vern9(); saveat=tsteps, tstops=tsteps,
    abstol=1e-12, reltol=1e-12, callback=cb_ground_truth)

target_points = sol_ground_truth(tsteps).u
target_tspan = problem_setup.tspan_target
test_tsteps = first(target_tspan):(problem_setup.Δt):last(target_tspan)

sol_full_trajectory = solve(
    remake(prob_ground_truth; tspan=target_tspan), Vern9(); tstops=test_tsteps,
    saveat=test_tsteps, callback=cb_ground_truth, abstol=1e-12, reltol=1e-12)

plot_trajectory(test_tsteps, sol_full_trajectory, "Ground Truth"; N=1,
    training_data=(target_points, tsteps), constraints, train_end=last(tsteps))

# Implement our neural network model
n_hidden = 3
hidden_dims = 128

model_part = Chain(Dense(4 => hidden_dims, relu),
    [Dense(hidden_dims, hidden_dims, relu) for _ in 1:(n_hidden - 1)]...,
    Dense(hidden_dims => 2))

smodel_part = ToSimpleChainsAdaptor((static(model_part[1].in_dims),), true)(model_part)

model = @compact(; smodel_part) do u
    q1, q2, p1, p2, us... = eachrow(u)
    p1_dot, p2_dot = eachrow(smodel_part(u))
    return stack((p1, p2, p1_dot, p2_dot, us...); dims=1)
end

hnn_model = Chain(Dense(4 => hidden_dims, relu),
    [Dense(hidden_dims, hidden_dims, relu) for _ in 1:(n_hidden - 1)]...,
    Dense(hidden_dims => 1))

# Config
begin
    minibatch_size = 40

    start_lr = 1.0e-3
    end_lr = 1.0e-3
    total_epochs1 = 1500
    lr_sched1 = Exp(start_lr,
        typeof(start_lr)((end_lr /
                          start_lr)^(1 / (total_epochs1 * length(Iterators.partition(
            1:size(problem_setup.u0, 2), minibatch_size)) - 1))))

    start_lr = 1.0e-3
    end_lr = 1.0e-4
    total_epochs2 = 500
    lr_sched2 = Exp(start_lr,
        typeof(start_lr)((end_lr /
                          start_lr)^(1 / (total_epochs2 * length(Iterators.partition(
            1:size(problem_setup.u0, 2), minibatch_size)) - 1))))

    optimisers_scheduler = (lr_sched1, lr_sched2)
    optimisers_solver = (Optimisers.AdamW(; eta=start_lr, lambda=1e-6),
        Optimisers.AdamW(; eta=start_lr, lambda=1e-6))
    optim_solver = (
        Optim.LBFGS(; linesearch=BackTracking()), Optim.LBFGS(; linesearch=BackTracking()))
    multiple_shooting_maxiters = (total_epochs1, 100)
    single_shooting_maxiters = (total_epochs2, 100)
end

## 1. Vanilla Neural ODE -- 1660s
node = NeuralODE(model, extrema(tsteps), VCAB3(); abstol=1e-3, reltol=1e-3, saveat=tsteps,
    sensealg=InterpolatingAdjoint(; autojacvec=ReverseDiffVJP(true)))
node_test = NeuralODE(
    model, target_tspan, Vern7(); abstol=1e-6, reltol=1e-6, tstops=test_tsteps)

trained_node = train_model(
    node, Xoshiro(0), problem_setup.u0, target_points, tsteps; model_test=node_test,
    test_tsteps, name="Vanilla NODE", single_shooting_threshold=1e-7,
    print_freq=50, optimisers_solver, optimisers_scheduler, minibatch_size,
    single_shooting_maxiters, constraints, multiple_shooting_maxiters, n_shoots=6)

## 2. Hamiltonian Neural ODE
hnode = NeuralHamiltonianODE(
    hnn_model, problem_setup.tspan, Tsit5(); abstol=1e-3, reltol=1e-3, saveat=tsteps,
    sensealg=InterpolatingAdjoint(; autojacvec=ReverseDiffVJP(true)))
hnode_test = NeuralHamiltonianODE(
    hnn_model, target_tspan, Vern7(); abstol=1e-6, reltol=1e-6, tstops=test_tsteps)

trained_hnode = train_model(
    hnode, Xoshiro(0), problem_setup.u0, target_points, tsteps; model_test=hnode_test,
    test_tsteps, name="Hamiltonian NODE", single_shooting_threshold=1e-7,
    print_freq=50, optimisers_solver, optimisers_scheduler, minibatch_size,
    single_shooting_maxiters, constraints, multiple_shooting_maxiters, n_shoots=6)

## 3. Stabilized   0.0036599  859.679085s
snode = StabilizedNeuralODE(model, constraints, 32.0, extrema(tsteps),
    VCAB3(); manifold_jacobian=constraints_jacobian, saveat=tsteps,
    sensealg=InterpolatingAdjoint(; autojacvec=ReverseDiffVJP(true)),
    abstol=1e-3, reltol=1e-3)
snode_test = StabilizedNeuralODE(
    model, constraints, 32.0, target_tspan, Vern7(); abstol=1e-6, reltol=1e-6)

trained_snode = train_model(
    snode, Xoshiro(0), problem_setup.u0, target_points, tsteps; model_test=snode_test,
    test_tsteps, name="Stabilized NODE", single_shooting_threshold=1e-7,
    print_freq=50, optimisers_solver, optimisers_scheduler, minibatch_size,
    single_shooting_maxiters, constraints, multiple_shooting_maxiters, n_shoots=6)

## 4. Manifold Projected Neural ODE  454.387229s 0.00277737
mnode = ManifoldProjectedNeuralODE(
    model, constraints, extrema(tsteps), VCAB3(); abstol=1e-3, reltol=1e-3,
    saveat=tsteps, sensealg=InterpolatingAdjoint(; autojacvec=ReverseDiffVJP(true)),
    manifold_jacobian=constraints_jacobian, verbose=true,
    projection_kwargs=(; abstol=1e-5, reltol=1e-5))
mnode_test = ManifoldProjectedNeuralODE(
    model, constraints, target_tspan, Vern7(); abstol=1e-6, tstops=test_tsteps,
    reltol=1e-6, projection_kwargs=(; abstol=1e-6, reltol=1e-6))

trained_mnode = train_model(
    mnode, Xoshiro(0), problem_setup.u0, target_points, tsteps; model_test=mnode_test,
    test_tsteps, name="Manifold Projected NODE", single_shooting_threshold=1e-7,
    print_freq=50, optimisers_solver, optimisers_scheduler, optim_solver, minibatch_size,
    single_shooting_maxiters, constraints, multiple_shooting_maxiters, n_shoots=6)

# Evaluation
st = Lux.initialstates(Xoshiro(0), model)

final_test_tspan = (0.0, 500.0)
final_test_tsteps = first(final_test_tspan):(problem_setup.Δt):last(final_test_tspan)

sol_full_trajectory_final = solve(
    remake(prob_ground_truth; tspan=final_test_tspan), Vern9(); tstops=final_test_tsteps,
    saveat=final_test_tsteps, callback=cb_ground_truth, abstol=1e-12, reltol=1e-12)

true_trajectory = sol_full_trajectory_final(final_test_tsteps)

node_trajectory = ManifoldNeuralODEs._update_tspan_saveat(
    trained_node, final_test_tspan, final_test_tsteps)(problem_setup.u0)(final_test_tsteps)
snode_trajectory = ManifoldNeuralODEs._update_tspan_saveat(
    trained_snode, final_test_tspan, final_test_tsteps)(problem_setup.u0)(final_test_tsteps)
mnode_trajectory = ManifoldNeuralODEs._update_tspan_saveat(
    trained_mnode, final_test_tspan, final_test_tsteps)(problem_setup.u0)(final_test_tsteps)

@inline function compute_rel_error(traj_pred, traj_true)
    err = Vector{Float64}(undef, length(traj_pred))
    for i in eachindex(err)
        err[i] = norm((traj_pred.u[i] .- traj_true.u[i]) ./ traj_true.u[i])
    end
    return err
end

node_error = compute_rel_error(node_trajectory, true_trajectory)[2:end]
snode_error = compute_rel_error(snode_trajectory, true_trajectory)[2:end]
mnode_error = compute_rel_error(mnode_trajectory, true_trajectory)[2:end]

L0 = constraints(problem_setup.u0, 0.0)

M_node = constraints.(node_trajectory.u, final_test_tsteps) .- (L0,)
M_snode = constraints.(snode_trajectory.u, final_test_tsteps) .- (L0,)
M_mnode = constraints.(mnode_trajectory.u, final_test_tsteps) .- (L0,)

begin
    fig = Figure(; size=(800, 400))
    # ax = Axis(fig[1, 1]; xlabel="Time", ylabel="Relative Error", yscale=log10)

    # l1 = lines!(
    #     ax, final_test_tsteps[2:end], node_error; label="Vanilla NODE", color=(:blue, 0.75))
    # l2 = lines!(ax, final_test_tsteps[2:end], snode_error;
    #     label="Stabilized NODE", color=(:red, 0.75))
    # l3 = lines!(ax, final_test_tsteps[2:end], mnode_error;
    #     label="Manifold Projected NODE", color=(:green, 0.75))

    ax = Axis(fig[1, 1]; xlabel="x", ylabel="y")

    lines!(ax, getindex.(node_trajectory.u, 1), getindex.(node_trajectory.u, 2);
        label="Vanilla NODE", color=(:blue, 0.75))
    lines!(ax, getindex.(snode_trajectory.u, 1), getindex.(snode_trajectory.u, 2);
        label="Stabilized NODE", color=(:red, 0.75))
    lines!(ax, getindex.(mnode_trajectory.u, 1), getindex.(mnode_trajectory.u, 2);
        label="Manifold Projected NODE", color=(:green, 0.75))

    ax = Axis(fig[1, 2]; xlabel="Time",
        ylabel=L"||\mathcal{M}(u(t), t)||_2", yaxisposition=:right)

    l4 = lines!(
        ax, final_test_tsteps, norm.(M_node); label="Vanilla NODE", color=(:blue, 0.75))
    l5 = lines!(
        ax, final_test_tsteps, norm.(M_snode); label="Stabilized NODE", color=(:red, 0.75))
    l6 = lines!(ax, final_test_tsteps, norm.(M_mnode);
        label="Manifold Projected NODE", color=(:green, 0.75))

    axislegend(ax; position=:rc)

    fig[0, :] = Label(fig, "Two Body Problem"; font=:bold, fontsize=20, tellwidth=false)

    fig
end

save("two_body_problem.pdf", fig)
