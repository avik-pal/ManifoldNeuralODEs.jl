# Configuration for the Optimiser: Seperate to allow sharing MS and SS code
@option mutable struct OptimisersOptimizerConfig
    name::String = "AdamW"
    lr_start::Float64 = 1.0e-3
    lr_end::Float64 = 1.0e-3
    adamw_lambda::Float64 = 1.0e-6
    scheduler::String = "CosAnneal"
    maxiters::Int = 1000
end

@option mutable struct OptimOptimizerConfig
    name::String = "LBFGS"
    line_search::String = "BackTracking"
    initial_stepnorm::Float64 = 1.0e-3
    maxiters::Int = 50
end

# Returns --> optimizer, scheduler, maxiters
function construct_optimizer(cfg::OptimisersOptimizerConfig, nbatches::Int=1)
    if cfg.name == "AdamW" || cfg.name == "Adam"  # Optimisers.jl
        scheduler = if cfg.lr_start == cfg.lr_end || cfg.scheduler == :none
            nothing
        elseif cfg.scheduler == "CosAnneal"
            ParameterSchedulers.CosAnneal(cfg.lr_start, cfg.lr_end, cfg.maxiters * nbatches)
        elseif cfg.scheduler == "Exp"
            decay = (cfg.lr_end / cfg.lr_start)^(1 / (cfg.maxiters * nbatches))
            ParameterSchedulers.Exp(cfg.lr_start, decay)
        else
            error("Unknown Scheduler: $(cfg.scheduler)")
        end
        if cfg.name == "Adam"
            return Optimisers.Adam(cfg.lr_start), scheduler, cfg.maxiters
        elseif cfg.name == "AdamW"
            return (Optimisers.AdamW(; eta=cfg.lr_start, lambda=cfg.adamw_lambda),
                scheduler, cfg.maxiters)
        end
    end
    error("Unknown Optimizer: $(cfg.name)")
end

function construct_optimizer(cfg::OptimOptimizerConfig, nbatches::Int=1)
    if cfg.name == "LBFGS" || cfg.name == "BFGS"  # Optim.jl
        linesearch = if cfg.line_search == "none"
            LineSearches.Static()
        elseif cfg.line_search == "BackTracking"
            LineSearches.BackTracking()
        elseif cfg.line_search == "HagerZhang"
            LineSearches.HagerZhang()
        else
            error("Unknown Line Search: $(cfg.line_search)")
        end
        if cfg.name == "LBFGS"
            return Optim.LBFGS(; linesearch), nothing, cfg.maxiters
        elseif cfg.name == "BFGS"
            return (Optim.BFGS(; linesearch, initial_stepnorm=cfg.initial_stepnorm),
                nothing, cfg.maxiters)
        end
    end
    error("Unknown Optimizer: $(cfg.name)")
end

@option mutable struct ShootingConfig
    multiple_shooting::Bool = false
    n_shoots::Int = 3
    start_opt::OptimisersOptimizerConfig = OptimisersOptimizerConfig()
    end_opt::OptimOptimizerConfig = OptimOptimizerConfig()
    threshold::Float64 = 1e-7
    multiple_shooting_factor::Float64 = 100
end

# Returns --> kwargs, start_opt, end_opt, scheduler
function construct_shooting(cfg::ShootingConfig, nbatches::Int=1)
    start_opt, sched, maxiters1 = construct_optimizer(cfg.start_opt, nbatches)
    end_opt, _, maxiters2 = construct_optimizer(cfg.end_opt, nbatches)
    if cfg.multiple_shooting
        return (
            (; multiple_shooting_maxiters=(maxiters1, maxiters2),
                multiple_shooting_factor=cfg.multiple_shooting_factor,
                multiple_shooting_threshold=cfg.threshold, n_shoots=cfg.n_shoots),
            start_opt,
            end_opt,
            sched)
    else
        return (
            (; single_shooting_threshold=cfg.threshold,
                single_shooting_maxiters=(maxiters1, maxiters2)),
            start_opt,
            end_opt,
            sched)
    end
end

@option mutable struct BaseMLPConfig
    hidden_dims::Int = 64
    activation::String = "tanh"
    hidden_layers::Int = 2
    use_simple_chains::Bool = true
end

function construct_base_model(cfg::BaseMLPConfig, in_dims::Int, out_dims::Int)
    act = cfg.activation == "tanh" ? tanh :
          cfg.activation == "relu" ? Lux.relu :
          cfg.activation == "gelu" ? Lux.gelu :
          error("Unknown activation: $(cfg.activation)")
    model = Chain(Dense(in_dims, cfg.hidden_dims, act),
        [Dense(cfg.hidden_dims, cfg.hidden_dims, act) for _ in 1:(cfg.hidden_layers - 1)]...,
        Dense(cfg.hidden_dims, out_dims))

    # TODO: For non-tracker that array option should be true
    return cfg.use_simple_chains ? ToSimpleChainsAdaptor((static(in_dims),), false)(model) :
           model
end

# Configuration for Training
@option mutable struct TrainingConfig
    # Neural Network
    base_mlp::BaseMLPConfig = BaseMLPConfig()  # Not the entire config. That is expt specific

    # Optimization
    minibatch = nothing
    eltype = "Float64"
    multiple_shooting_config::ShootingConfig = ShootingConfig(; multiple_shooting=true)
    single_shooting_config::ShootingConfig = ShootingConfig()

    # Printing and Such
    print_freq::Int = 50
    plot_every::Int = 50
end

function construct_training_kwargs(cfg::TrainingConfig, u0::AbstractMatrix)
    nbatches = cfg.minibatch === nothing ? 1 :
               length(Iterators.partition(1:size(u0, 2), cfg.minibatch))

    single_shooting_kwargs, ss_start_opt, ss_end_opt, ss_scheduler = construct_shooting(
        cfg.single_shooting_config, nbatches)
    multiple_shooting_kwargs, ms_start_opt, ms_end_opt, ms_scheduler = construct_shooting(
        cfg.multiple_shooting_config, nbatches)

    eltype_fn = cfg.eltype === nothing ? identity :
                cfg.eltype == "Float64" ? Lux.f64 :
                cfg.eltype == "Float32" ? Lux.f32 : error("Unknown eltype: $(cfg.eltype)")

    return (; single_shooting_kwargs..., multiple_shooting_kwargs...,
        optimisers_solver=(ms_start_opt, ss_start_opt),
        optimisers_scheduler=(ms_scheduler, ss_scheduler),
        optim_solver=(ss_end_opt, ms_end_opt), eltype_fn,
        minibatch_size=cfg.minibatch === nothing ? size(u0, 2) : cfg.minibatch,
        print_freq=cfg.print_freq, plot_every=cfg.plot_every)
end

# Overall Experiment Settings
@option mutable struct ExperimentConfig
    model::String
    augment_dim::Int = 0

    experiment_number::Int = -1

    name::String = "manifold_neural_odes_experiment"
    seed::Int = 0
    training::TrainingConfig = TrainingConfig()
    directory::String = tempname()
end

function concretetize_experiment_config(cfg::ExperimentConfig)
    expt_dir = cfg.directory
    endswith(expt_dir, "xxxx") && (expt_dir = replace(expt_dir,
        "xxxx" => cfg.model *
                  "_augmentdim_" *
                  string(cfg.augment_dim) *
                  "_seed_" *
                  string(cfg.seed) *
                  "_" *
                  string(now())))
    mkpath(expt_dir)
    @info @sprintf "[%s] Experiment Directory: %s\n" string(now()) expt_dir
    cfg.directory = expt_dir

    if cfg.model == "hnode" && cfg.training.base_mlp.use_simple_chains
        @warn @sprintf "[%s] Can't use SimpleChains for HNODEs\n" string(now())
        cfg.training.base_mlp.use_simple_chains = false
    end

    # Pin the threads to avoid interference
    if cfg.experiment_number > 0
        ThreadPinning.pinthreads(collect(Iterators.partition(
            0:ThreadPinning.ncputhreads(), Threads.nthreads()))[cfg.experiment_number])
    end

    LinearAlgebra.BLAS.set_num_threads(min(
        Threads.nthreads() ÷ 2, LinearAlgebra.BLAS.get_num_threads()))
    ThreadPinning.threadinfo(; blas=true)

    @info @sprintf "[%s] Experiment Configuration:\n" string(now())
    pprint(cfg; indent=4) # Pretty Print the configuration
    println()

    return cfg
end
