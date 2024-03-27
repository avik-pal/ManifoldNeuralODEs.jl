using BatchedRoutines, FastClosures, Lux, ManifoldNeuralODEs, OrdinaryDiffEq,
      SciMLSensitivity, StableRNGs, Statistics
using ComponentArrays: ComponentArray
using Optimization, OptimizationOptimisers, OptimizationOptimJL
using CairoMakie, Printf

const rng = StableRNG(0)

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

function initial_conditions(N::Int, ::Type{T}=Float64) where {T}
    e = 1 // 2 .+ rand(rng, T, N) ./ 5  # eccentricity drawn from [0.5, 0.7]
    return (stack((1 .- e, zeros(T, N), zeros(T, N), sqrt.((1 .+ e) ./ (1 .- e))); dims=1))
end

function constraints(u, p, t)
    q1, q2, p1, p2 = eachrow(u)
    return reshape(q1 .* p2 .- q2 .* p1, 1, :)
end

function constraints_jacobian(u, p, t)
    q1, q2, p1, p2 = eachrow(u)
    return reshape(stack((p2, -p1, -q2, q1); dims=1), 1, 4, :)
end

## TODO: Train on larger datasets
u0_train_generator = initial_conditions(128, Float64)  # For High Accuracy
u0_train = Float64.(u0_train_generator)
H₀ = hamiltonian(u0_train_generator)
period = maximum(@. 2π * (2 * abs(H₀))^(-3 / 2))  # We want one full period for each trajectory
const tsteps = 0.0:0.05:(2period)

# Generate Training Data
cb_generator = SingleFactorizeManifoldProjection(
    (u, p, t) -> constraints(u, p, t) .- constraints(u0_train_generator, p, t);
    save=false, abstol=1e-12, reltol=1e-12)
prob_generator = ODEProblem(two_body_dynamics, u0_train_generator, extrema(tsteps))
sol_train_high_accuracy = solve(prob_generator, Vern9(); callback=cb_generator)

target_points = map(Base.Fix1(broadcast, Float64), sol_train_high_accuracy(tsteps).u)

# Plotting
function plot_trajectories(pred_traj, title; N=1, tsteps=tsteps, true_trajectory=nothing)
    fig = Figure(; size=(516 * (2 - (true_trajectory === nothing)), 516))
    ax = Axis(fig[1, 1]; xlabel="x", ylabel="y")
    pred_traj = Array(pred_traj(tsteps))
    for i in 1:min(N, size(pred_traj, 2))
        lines!(ax, pred_traj[1, i, :], pred_traj[2, i, :]; colormap=:seaborn_bright)
    end

    if true_trajectory !== nothing
        ax.title = "Predicted Trajectory"
        ax = Axis(fig[1, 2]; xlabel="x", ylabel="y")
        true_trajectory = Array(true_trajectory(tsteps))
        for i in 1:min(N, size(true_trajectory, 2))
            lines!(ax, true_trajectory[1, i, :],
                true_trajectory[2, i, :]; colormap=:seaborn_bright)
        end
        ax.title = "True Trajectory"
    end

    fig[0, :] = Label(fig, title; font=:bold, fontsize=20, tellwidth=false)
    return fig
end

plot_trajectories(sol_train_high_accuracy, "Ground Truth"; N=16, tsteps=0.0:0.01:(2period))

# Training Helpers
function loss_neuralode_multiple_shooting(model, u0, target, ps)
    preds, loss_ms = ManifoldNeuralODEs.multiple_shooting(
        model, ps, target, tsteps; n_shoots=3, λ=100.0)
    loss = zero(eltype(u0))
    for i in eachindex(preds)
        loss += mean(abs2, preds[i] .- target[i])
    end
    loss /= length(preds)
    return loss + loss_ms, loss, loss_ms
end

function loss_neuralode(model, u0, target, ps)
    preds = model(u0, ps).u
    loss = zero(eltype(u0))
    for i in eachindex(preds)
        loss += mean(abs2, preds[i] .- target[i])
    end
    loss /= length(preds)
    return loss
end

model = Chain(Dense(4, 32, gelu), [Dense(32, 32, gelu) for _ in 1:4]..., Dense(32, 4))

hnn_model = Chain(Dense(4, 32, gelu), [Dense(32, 32, gelu) for _ in 1:4]..., Dense(32, 1))

function train_model(node, name::String, rng, u0, target; print_freq=10, doplot=true,
        node_test=node, ps_resume=nothing, maxiters_1=1000,
        maxiters_2=100, multiple_shooting_threshold=10.0f0, pretrain=1000)
    ps, st = Lux.setup(rng, node) |> f64
    if ps_resume === nothing
        ps = ComponentArray(ps)
    else
        ps = ComponentArray(ps_resume)
    end

    st_ = st

    if pretrain > 0 && node isa ManifoldProjectedNeuralODE
        st = Lux.update_state(st, :disable_callback, Val(true))

        node_model = StatefulLuxLayer(node, nothing, st)
        opt_node = @closure (ps, _) -> begin
            return loss_neuralode_multiple_shooting(node_model, u0, target, ps)
        end

        opt_f = OptimizationFunction(opt_node, AutoZygote())
        opt_prob = OptimizationProblem(opt_f, ps, nothing)

        i = Ref(0)
        timer = Ref(0.0)
        node_cb_ms = @closure (ps, loss, loss_main, loss_ms) -> begin
            i[] += 1
            t1 = time()
            if i[] % print_freq == 0
                @printf "%25s %10s Pretraining Epoch: %05d %10s Loss: %12g %10s Loss MS: %12g %10s Time Elapsed: %6fs\n" name "" i[] "" loss_main "" loss_ms "" (time()-timer[])
                if doplot
                    sol = first(node_test(u0, ps.u, st_))
                    display(plot_trajectories(
                        sol, "[$name] Predicted Trajectory"; N=3, tsteps=0.0:0.001:16.0))
                end
            end
            timer[] -= time() - t1
            return loss_ms ≤ multiple_shooting_threshold
        end

        timer[] = time()
        opt_result = solve(opt_prob, OptimizationOptimisers.Adam(0.003);
            callback=node_cb_ms, maxiters=pretrain)
        ps = opt_result.u

        if i[] < pretrain
            @info "Multiple Shooting Threshold reached. Switching to regular training."

            opt_node2 = @closure (ps, _) -> begin
                return loss_neuralode(node_model, u0, target, ps)
            end

            opt_f = OptimizationFunction(opt_node2, AutoZygote())
            opt_prob = OptimizationProblem(opt_f, ps, nothing)

            node_cb_ss = @closure (ps, loss) -> begin
                i[] += 1
                t1 = time()
                if i[] % print_freq == 0
                    @printf "%25s %10s Pretraining Epoch: %05d %10s Loss: %12g %10s Loss MS: %12g %10s Time Elapsed: %6fs\n" name "" i[] "" loss "" 0 "" (time()-timer[])
                    if doplot
                        sol = first(node_test(u0, ps.u, st_))
                        display(plot_trajectories(sol, "[$name] Predicted Trajectory";
                            N=3, tsteps=0.0:0.001:16.0))
                    end
                end
                timer[] -= time() - t1
                return loss ≤ 1e-5
            end

            opt_result = solve(opt_prob, OptimizationOptimisers.Adam(0.003);
                callback=node_cb_ss, maxiters=pretrain - i[])
            ps = opt_result.u
        end

        @info "Pretraining completed successfully. Switching to regular training."
        maxiters_1 -= pretrain

        pretrain_timer = timer[]
    end

    st = Lux.update_state(st, :disable_callback, Val(false))
    node_model = StatefulLuxLayer(node, nothing, st)

    opt_node = @closure (ps, _) -> begin
        return loss_neuralode_multiple_shooting(node_model, u0, target, ps)
    end

    opt_f = OptimizationFunction(opt_node, AutoZygote())
    opt_prob = OptimizationProblem(opt_f, ps, nothing)

    i = Ref(0)
    timer = Ref(0.0)
    node_cb_ms = @closure (ps, loss, loss_main, loss_ms) -> begin
        i[] += 1
        t1 = time()
        if i[] % print_freq == 0
            @printf "%25s %10s Epoch: %05d %10s Loss: %12g %10s Loss MS: %12g %10s Time Elapsed: %6fs\n" name "" i[] "" loss_main "" loss_ms "" (time()-timer[])
            if doplot
                sol = first(node_test(u0, ps.u, st_))
                display(plot_trajectories(
                    sol, "[$name] Predicted Trajectory"; N=3, tsteps=0.0:0.001:16.0))
            end
        end
        timer[] -= time() - t1
        return loss_ms ≤ multiple_shooting_threshold
    end

    node_cb_ss = @closure (ps, loss) -> begin
        i[] += 1
        t1 = time()
        if i[] % print_freq == 0
            @printf "%25s %10s Epoch: %05d %10s Loss: %12g %10s Loss MS: %12g %10s Time Elapsed: %6fs\n" name "" i[] "" loss "" 0 "" (time()-timer[])
            if doplot
                sol = first(node_test(u0, ps.u, st_))
                display(plot_trajectories(
                    sol, "[$name] Predicted Trajectory"; N=3, tsteps=0.0:0.001:16.0))
            end
        end
        timer[] -= time() - t1
        return loss ≤ 1e-5
    end

    timer[] = @isdefined(pretrain_timer) ? pretrain_timer : time()
    opt_result = solve(opt_prob, OptimizationOptimisers.Adam(0.003);
        callback=node_cb_ms, maxiters=maxiters_1)

    # if opt_result.stats.iterations < maxiters_1  # Optimization.jl bug doesn't work
    if i[] < maxiters_1
        @info "Multiple Shooting Threshold reached. Switching to regular training."

        opt_node2 = @closure (ps, _) -> begin
            return loss_neuralode(node, u0, target, ps, st)
        end
        opt_f = OptimizationFunction(opt_node2, AutoZygote())
        opt_prob = OptimizationProblem(opt_f, opt_result.u, nothing)
        opt_result = solve(opt_prob, OptimizationOptimisers.Adam(0.003);
            callback=node_cb_ss, maxiters=maxiters_1 - i[])

        if i[] < maxiters_1
            @info "Early stopping due to convergence."
            return opt_result.u
        end

        opt_prob2 = OptimizationProblem(opt_f, opt_result.u, nothing)
        opt_result2 = solve(opt_prob, OptimizationOptimJL.LBFGS(); callback=node_cb_ss,
            maxiters=maxiters_2, allow_f_increases=true)
        return opt_result2.u
    end

    opt_prob2 = OptimizationProblem(opt_f, opt_result.u, nothing)
    opt_result2 = solve(opt_prob2, OptimizationOptimJL.LBFGS(); callback=node_cb_ms,
        maxiters=maxiters_2, allow_f_increases=true)

    if opt_result2.stats.iterations < maxiters_2
        @info "Multiple Shooting Threshold reached. Switching to regular training."

        opt_node2 = @closure (ps, _) -> begin
            return loss_neuralode(node, u0, target, ps, st)
        end
        opt_f = OptimizationFunction(opt_node2, AutoZygote())
        opt_prob2 = OptimizationProblem(opt_f, opt_result2.u, nothing)
        opt_result2 = solve(opt_prob2, OptimizationOptimJL.LBFGS(); callback=node_cb_ss,
            maxiters=maxiters_2 - opt_result2.stats.iterations, allow_f_increases=true)
    end

    return opt_result2.u
end

# Testing Different Models
#    1. Vanilla Neural ODE
#    2. Hamiltonian Neural ODE
#    3. Stabilized Neural ODE
#    4. Manifold Projected Neural ODE
# TODO: Augmented versions for all of these

## 1. Vanilla Neural ODE
node = NeuralODE(model, Float64.(prob_generator.tspan), Tsit5(); abstol=1e-5, reltol=1e-5,
    saveat=tsteps, sensealg=InterpolatingAdjoint(; autojacvec=ZygoteVJP()))
node_test = NeuralODE(model, (0.0, 16.0), Tsit5(); abstol=1e-6, reltol=1e-3)
ps_node = train_model(
    node, "Vanilla NeuralODE", rng, u0_train, target_points; node_test=node_test)

## 2. Hamiltonian Neural ODE

## 3. Stabilized
snode = StabilizedNeuralODE(model, constraints, 1.0, Float64.(prob_generator.tspan),
    Tsit5(); manifold_jacobian=constraints_jacobian,
    sensealg=InterpolatingAdjoint(; autojacvec=ZygoteVJP()), abstol=1e-3, reltol=1e-3)
snode_test = StabilizedNeuralODE(
    model, constraints, 1.0, (0.0, 16.0), Tsit5(); abstol=1e-6, reltol=1e-3)
ps_snode = train_model(
    snode, "Stabilized NeuralODE", rng, u0_train, target_points; node_test=snode_test)

## 4. Manifold Projected Neural ODE
mnode = ManifoldProjectedNeuralODE(
    model, constraints, Float64.(prob_generator.tspan), Tsit5(); abstol=1e-5, reltol=1e-5,
    saveat=tsteps, sensealg=InterpolatingAdjoint(; autojacvec=ZygoteVJP()),
    manifold_jacobian=constraints_jacobian, verbose=true,
    projection_kwargs=(; abstol=1e-5, reltol=1e-5))
mnode_test = ManifoldProjectedNeuralODE(
    model, constraints, (0.0, 16.0), Vern7(); abstol=1e-6,
    reltol=1e-6, projection_kwargs=(; abstol=1e-5, reltol=1e-5))
ps_mnode = train_model(mnode, "Manifold Projected NeuralODE", rng, u0_train,
    target_points; node_test=mnode_test, pretrain=1000, maxiters_1=5000)
