using ArrayInterface: aos_to_soa
using CairoMakie: save
using CommonSolve: solve
using Dates: now
using Lux: Lux, @compact
using ManifoldNeuralODEs: ManifoldNeuralODEs, SimpleManifoldProjection
using ManifoldNeuralODEsExperiments: ManifoldNeuralODEsExperiments, ExperimentConfig,
                                     concretetize_experiment_config, DCDCConverter,
                                     plot_trajectory
using OrdinaryDiffEq: remake, ODEProblem, Tsit5, Vern7, Vern9, VCAB3
using Printf: @sprintf
using SciMLSensitivity: ReverseDiffVJP, ZygoteVJP, InterpolatingAdjoint, BacksolveAdjoint
using SimpleConfig: define_configuration

# Setup the Problem Configuration
function generate_problem_setup(cfg::ExperimentConfig)
    @info @sprintf "[%s] Setting up the problem.\n" string(now())
    problem_setup = ManifoldNeuralODEsExperiments.ProblemSetup(
        DCDCConverter, cfg.seed, Float64, 40)

    constraints = ManifoldNeuralODEsExperiments.constraints(problem_setup.system)
    constraints_jacobian = ManifoldNeuralODEsExperiments.constraints_jacobian(problem_setup.system)

    cb_ground_truth = SimpleManifoldProjection(
        (u, t) -> constraints(u, t) .- constraints(problem_setup.u0, 0.0);
        save=false, abstol=1e-12, reltol=1e-12)
    prob_ground_truth = ODEProblem(
        problem_setup.system, problem_setup.u0, problem_setup.tspan, problem_setup.p)
    sol_ground_truth = solve(
        prob_ground_truth, Vern9(); saveat=problem_setup.Δt, tstops=problem_setup.Δt,
        abstol=1e-12, reltol=1e-12, callback=cb_ground_truth)

    tsteps = first(problem_setup.tspan):(problem_setup.Δt):last(problem_setup.tspan)
    target_points = sol_ground_truth(tsteps).u
    target_tspan = problem_setup.tspan_target
    test_tsteps = first(target_tspan):(problem_setup.Δt):last(target_tspan)

    sol_full_trajectory = solve(
        remake(prob_ground_truth; tspan=target_tspan), Vern9(); tstops=test_tsteps,
        saveat=test_tsteps, callback=cb_ground_truth, abstol=1e-12, reltol=1e-12)
    fig = plot_trajectory(test_tsteps, sol_full_trajectory, "Ground Truth"; N=2,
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

function Lux.apply(layer::Lux.CompactLuxLayer{:TD_DCConverter},
        x::ManifoldNeuralODEs.ArrayAndTime, ps, st::NamedTuple)
    y, st = layer(x, ps, st)
    return ManifoldNeuralODEs.ArrayAndTime(y, x.time), st
end

function build_model(cfg::ExperimentConfig, tsteps, target_tspan, constraints,
        constraints_jacobian, test_tsteps, problem_setup)
    @assert cfg.model ∈ ("node", "mnode", "snode")

    base_model = ManifoldNeuralODEsExperiments.construct_base_model(
        cfg.training.base_mlp, 4, 3)
    model = @compact(; main_model=base_model,
        period=problem_setup.system.period,
        μ=problem_setup.system.μ,
        dispatch=:TD_DCConverter) do u::ManifoldNeuralODEs.ArrayAndTime
        T = eltype(u.array)
        s = ((u.time % period) ≥ μ * period)
        sf = aos_to_soa(ManifoldNeuralODEs.fill_like(u.array, T(s), (1, size(u.array, 2))))
        x_ = vcat(u.array, sf)
        return main_model(x_)
    end

    if cfg.augment_dim != 0
        error("Augment Dim not implemented yet")
    end

    sensealg = InterpolatingAdjoint(; autojacvec=ReverseDiffVJP(false))
    if cfg.model == "node"
        node = ManifoldNeuralODEs.NeuralODE(
            model, extrema(tsteps), Tsit5(); abstol=1e-6, reltol=1e-3,
            saveat=tsteps, sensealg, verbose=false, maxiters=25)
        node_test = ManifoldNeuralODEs.NeuralODE(
            model, target_tspan, Vern7(); saveat=test_tsteps,
            tstops=test_tsteps, abstol=1e-6, reltol=1e-6)
    elseif cfg.model == "mnode"
        node = ManifoldNeuralODEs.ManifoldProjectedNeuralODE(
            model, constraints, extrema(tsteps), Tsit5(); abstol=1e-6, reltol=1e-3,
            saveat=tsteps, manifold_jacobian=constraints_jacobian, verbose=false,
            sensealg, projection_kwargs=(; abstol=1e-6, reltol=1e-6), maxiters=25)
        node_test = ManifoldNeuralODEs.ManifoldProjectedNeuralODE(
            model, constraints, target_tspan, Vern7(); saveat=test_tsteps,
            tstops=test_tsteps, abstol=1e-6, reltol=1e-6,
            projection_kwargs=(; abstol=1e-6, reltol=1e-6))
    elseif cfg.model == "snode"
        node = ManifoldNeuralODEs.StabilizedNeuralODE(
            model, constraints, 3.0, extrema(tsteps), Tsit5(); abstol=1e-6,
            reltol=1e-3, manifold_jacobian=constraints_jacobian,
            saveat=tsteps, sensealg, verbose=false, maxiters=25)
        node_test = ManifoldNeuralODEs.StabilizedNeuralODE(
            model, constraints, 3.0, target_tspan, Vern7();
            tstops=test_tsteps, saveat=test_tsteps, abstol=1e-6, reltol=1e-6)
    else
        error("Unknown model")
    end

    @info @sprintf "[%s] Model Setup Completed.\n" string(now())

    return node, node_test
end

function main()
    cfg = concretetize_experiment_config(define_configuration(
        ExperimentConfig, joinpath(@__DIR__, "configs", "converter.yml")))

    (problem_setup, cb_ground_truth, tsteps, target_points, target_tspan, test_tsteps, constraints, constraints_jacobian, test_targets) = generate_problem_setup(cfg)

    node, node_test = build_model(cfg, tsteps, target_tspan, constraints,
        constraints_jacobian, test_tsteps, problem_setup)

    ManifoldNeuralODEsExperiments.train_model(
        node, problem_setup.u0, target_points, tsteps, cfg; test_targets,
        problem_setup.u0_test, test_tsteps, model_test=node_test, constraints)

    return cfg
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
