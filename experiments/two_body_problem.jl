begin
    import Pkg
    Pkg.activate(@__DIR__)
    Pkg.instantiate()
    push!(LOAD_PATH, joinpath(@__DIR__, ".."))
    @info "Current Environment Stack:" LOAD_PATH
end

using ManifoldNeuralODEs, OrdinaryDiffEq, LinearAlgebra, Random, StableRNGs, Boltz,
      ComponentArrays
using Optimization, OptimizationOptimJL, OptimizationOptimisers, LineSearches
using OnlineStats, Printf, Statistics
using JLD2

@isdefined(includet) ? includet("plotting.jl") : include("plotting.jl")

function initial_conditions(rng::AbstractRNG, ::Type{T}, N::Int) where {T}
    e = (1 // 2) .+ (rand(rng, T, N) ./ 5) # eccentricity drawn from [0.5, 0.7]
    return stack(
        (
            1 .- e,
            zeros(T, N),
            zeros(T, N),
            sqrt.((1 .+ e) ./ (1 .- e))
        );
        dims=1
    )
end

function two_body_problem(u, p, t)
    q1, q2, p1, p2 = eachrow(u)
    denom = (q1 .^ 2 .+ q2 .^ 2) .^ (3 // 2)
    return stack(
        (
            p1,
            p2,
            -q1 ./ denom,
            -q2 ./ denom
        );
        dims=1
    )
end

function hamiltonian(u::AbstractMatrix{T}) where {T}
    q1, q2, p1, p2 = eachrow(u)
    return @. T(1 // 2) * (p1^2 + p2^2) - T(1) / sqrt(q1^2 + q2^2)
end

function constraints(u, _)
    q1, q2, p1, p2 = eachrow(u)
    return reshape(q1 .* p2 .- q2 .* p1, 1, :)
end

function constraints_jacobian(u, _)
    q1, q2, p1, p2 = eachrow(u)
    return reshape(stack((p2, -p1, -q2, q1); dims=1), 1, 4, :)
end

function generate_training_data(; N::Int=64, T::Type{<:AbstractFloat}=Float64)
    @info "setting up the TwoBodyProblem dataset"

    filepath = joinpath(@__DIR__, "../data", "two_body_problem_$(N)_$(T).jld2")
    if isfile(filepath)
        @info "found stored data, loading it!"
        target_points = load(filepath, "target_points")
        target_tsteps = load(filepath, "target_tsteps")

        u0 = target_points[1]
        init_g = constraints(u0, nothing)
        constraints_corrected = (u, t) -> constraints(u, t) .- init_g
        max_err = maximum(
            Base.Fix1(maximum, abs), constraints_corrected.(target_points, target_tsteps))
        @info "max_err: $(max_err)"

        if max_err > 1e-9
            @warn "max_err: $(max_err) is too large, regenerating the data!"
            rm(filepath)
        else
            return target_points, target_tsteps
        end
    end

    @info "dataset not found, generating it!"

    u0 = initial_conditions(StableRNG(1234), T, N)
    Δt = 0.1

    H = hamiltonian(u0)
    period = maximum(@. 2π * (2 * abs(H))^(-3 / 2)) + Δt
    tspan = (0.0, period)

    @info "tspan: $(tspan)"

    init_g = constraints(u0, nothing)
    constraints_corrected = (u, t) -> constraints(u, t) .- init_g
    callback = ManifoldProjection(
        constraints_corrected; save=true, manifold_jacobian=constraints_jacobian,
        single_factorize=false)

    prob = ODEProblem(two_body_problem, u0, tspan, nothing)

    @info "solving the problem"

    sol = solve(prob; callback, abstol=1e-12, reltol=1e-12, saveat=Δt, tstops=Δt)

    @info "solving the problem completed!"

    @info "cleaning up the solution"

    target_points, target_tsteps = ManifoldNeuralODEs.unique_points(sol; saveat=Δt)
    max_err = maximum(
        Base.Fix1(maximum, abs), constraints_corrected.(target_points, target_tsteps))
    @info "max_err: $(max_err)"

    max_err > 1e-9 && error("max_err: $(max_err) is too large...")

    mkpath(dirname(filepath))
    jldsave(filepath; target_points, target_tsteps)

    @info "saved the data to $(filepath)!"

    return target_points, target_tsteps
end

target_points, target_tsteps = generate_training_data();

# TODO: make a proper function for this
u0_data, ts_data, target_data = ManifoldNeuralODEs.split_data_into_overlapping_batches(
    target_points, target_tsteps, 16, 2);

device_iterator = DeviceIterator(cpu_device(), zip(u0_data, ts_data, target_data));

base_model = Layers.MLP(4, (64, 64, 2), tanh)
second_order_model = @compact(; model=base_model) do u
    q1, q2, p1, p2 = eachrow(u)
    p1̇_dot, p2̇_dot = eachrow(model(u))
    @return stack((p1, p2, p1̇_dot, p2̇_dot); dims=1)
end

# node = ArbitraryTimeNeuralODE(
#     NeuralODE(second_order_model, extrema(target_tsteps), Tsit5(); abstol=1e-5,
#     reltol=1e-3, save_everystep=false),
# )

node = ArbitraryTimeNeuralODE(
    ManifoldProjectedNeuralODE(second_order_model, constraints, extrema(target_tsteps),
    Tsit5(); abstol=1e-5, reltol=1e-3, save_everystep=false),
)

ps, st = Lux.setup(Random.default_rng(), node) |> f64;
ps = ComponentArray(ps);

smodel = StatefulLuxLayer{true}(node, nothing, st)

predictions, _ = node((target_points[1], nothing), ps, Lux.testmode(st))

function loss_function(θ, (u0s, ts, targets))
    pred = smodel((u0s, ts), θ)
    return ManifoldNeuralODEs.compute_mse_loss(pred.u, targets)
end

running_loss = OnlineStats.CircBuff(Float64, 32; rev=true)

function simple_callback(opt_state, loss)
    fit!(running_loss, loss)
    if opt_state.iter % 10 == 1
        m = mean(OnlineStats.value(running_loss))
        s = std(OnlineStats.value(running_loss))
        @printf "[%5d] loss: %.6f (mean: %.6f, std: %.6f)\n" opt_state.iter loss m s
    end
    return false
end

opt_func = OptimizationFunction(loss_function, AutoZygote())
opt_prob = OptimizationProblem(opt_func, ps, device_iterator)

res_adam = solve(
    opt_prob, Optimisers.Adam(0.001f0); epochs=10, callback=simple_callback)

opt_prob2 = OptimizationProblem(
    opt_func, res_adam.u, (target_points[1], target_tsteps, target_points))

res_lbfgs = solve(
    opt_prob2, BFGS(); maxiters=1000, callback=simple_callback,
    allow_f_increases=true)
