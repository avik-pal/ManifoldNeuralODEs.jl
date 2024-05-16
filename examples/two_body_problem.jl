# Two Body Problem
using CairoMakie: save
using CommonSolve: solve
using Dates: now
using Lux: Lux
using ManifoldNeuralODEs: ManifoldNeuralODEs, SimpleManifoldProjection
using ManifoldNeuralODEsExperiments: ManifoldNeuralODEsExperiments, ExperimentConfig,
                                     concretetize_experiment_config, TwoBodyProblem,
                                     plot_trajectory
using OrdinaryDiffEq: remake, ODEProblem, Tsit5, Vern7, Vern9, VCAB3
using Printf: @sprintf
using SciMLSensitivity: ReverseDiffVJP, ZygoteVJP, InterpolatingAdjoint, BacksolveAdjoint,
                        TrackerAdjoint
using SimpleConfig: define_configuration

# Setup the Problem Configuration
function generate_problem_setup(cfg::ExperimentConfig)
    @info @sprintf "[%s] Setting up the problem.\n" string(now())
    problem_setup = ManifoldNeuralODEsExperiments.ProblemSetup(
        TwoBodyProblem, cfg.seed, Float64, 40)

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
    fig = plot_trajectory(test_tsteps, sol_full_trajectory, "Ground Truth"; N=1,
        training_data=(target_points, tsteps), constraints, train_end=last(tsteps))

    plot_path = joinpath(cfg.directory, "ground_truth.pdf")
    save(plot_path, fig)

    cb_ground_truth2 = SimpleManifoldProjection(
        (u, t) -> constraints(u, t) .- constraints(problem_setup.u0_test, 0.0);
        save=false, abstol=1e-12, reltol=1e-12)
    sol_test_trajectory = solve(
        remake(prob_ground_truth; u0=problem_setup.u0_test, tspan=target_tspan),
        Vern9(); tstops=test_tsteps, saveat=test_tsteps,
        callback=cb_ground_truth2, abstol=1e-12, reltol=1e-12)
    test_targets = sol_test_trajectory(test_tsteps).u

    return (problem_setup, cb_ground_truth, tsteps, target_points, target_tspan,
        test_tsteps, constraints, constraints_jacobian, test_targets)
end

function build_model(cfg::ExperimentConfig, tsteps, target_tspan,
        constraints, constraints_jacobian, test_tsteps)
    @assert cfg.model ∈ ("node", "hnode", "mnode", "snode")
    if cfg.model == "hnode"
        model = ManifoldNeuralODEsExperiments.construct_base_model(
            cfg.training.base_mlp, 4, 1)
    else
        base_model = ManifoldNeuralODEsExperiments.construct_base_model(
            cfg.training.base_mlp, 4, 2)
        model = Lux.@compact(; base_model) do u
            q1, q2, p1, p2 = eachrow(u)
            p1_dot, p2_dot = eachrow(base_model(u))
            @return Lux.__stack1((p1, p2, p1_dot, p2_dot))
        end
    end

    if cfg.augment_dim != 0
        error("Augment Dim not implemented yet")
    end

    # sensealg = cfg.model == "hnode" ? BacksolveAdjoint(; autojacvec=ZygoteVJP()) :
    #            BacksolveAdjoint(; autojacvec=ReverseDiffVJP(true))
    sensealg = TrackerAdjoint()

    if cfg.model == "node"
        node = ManifoldNeuralODEs.NeuralODE(
            model, extrema(tsteps), Tsit5(); abstol=1e-5, reltol=1e-3,
            saveat=tsteps, sensealg, save_everystep=false)
        node_test = ManifoldNeuralODEs.NeuralODE(
            model, target_tspan, Vern7(); saveat=test_tsteps, abstol=1e-6, reltol=1e-6)
    elseif cfg.model == "hnode"
        node = ManifoldNeuralODEs.NeuralHamiltonianODE(
            model, extrema(tsteps), Tsit5(); abstol=1e-5, reltol=1e-3,
            saveat=tsteps, sensealg, save_everystep=false)
        node_test = ManifoldNeuralODEs.NeuralHamiltonianODE(
            model, target_tspan, Vern7(); saveat=test_tsteps, abstol=1e-6, reltol=1e-6)
    elseif cfg.model == "mnode"
        node = ManifoldNeuralODEs.ManifoldProjectedNeuralODE(
            model, constraints, extrema(tsteps), Tsit5(); abstol=1e-5,
            manifold_jacobian=constraints_jacobian, reltol=1e-3, saveat=tsteps, sensealg,
            projection_kwargs=(; abstol=1e-5, reltol=1e-5), save_everystep=false)
        node_test = ManifoldNeuralODEs.ManifoldProjectedNeuralODE(
            model, constraints, target_tspan, Vern7(); saveat=test_tsteps,
            abstol=1e-6, reltol=1e-6, projection_kwargs=(; abstol=1e-6, reltol=1e-6))
    elseif cfg.model == "snode"
        node = ManifoldNeuralODEs.StabilizedNeuralODE(
            model, constraints, 5.0, extrema(tsteps), Tsit5(); abstol=1e-5,
            reltol=1e-3, manifold_jacobian=constraints_jacobian,
            saveat=tsteps, sensealg, save_everystep=false)
        node_test = ManifoldNeuralODEs.StabilizedNeuralODE(
            model, constraints, 5.0, target_tspan, Vern7();
            saveat=test_tsteps, abstol=1e-6, reltol=1e-6)
    else
        error("Unknown model")
    end

    @info @sprintf "[%s] Model Setup Completed.\n" string(now())

    return node, node_test
end

function main()
    cfg = concretetize_experiment_config(define_configuration(
        ExperimentConfig, joinpath(@__DIR__, "configs", "two_body_problem.yml")))

    (problem_setup, cb_ground_truth, tsteps, target_points, target_tspan, test_tsteps, constraints, constraints_jacobian, test_targets) = generate_problem_setup(cfg)

    node, node_test = build_model(
        cfg, tsteps, target_tspan, constraints, constraints_jacobian, test_tsteps)

    ManifoldNeuralODEsExperiments.train_model(
        node, problem_setup.u0, target_points, tsteps, cfg; test_targets,
        problem_setup.u0_test, test_tsteps, model_test=node_test, constraints)

    return cfg
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
