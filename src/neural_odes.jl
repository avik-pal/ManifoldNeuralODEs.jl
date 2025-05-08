abstract type AbstractNeuralODE <: LuxCore.AbstractLuxWrapperLayer{:model} end

function LuxCore.initialstates(rng::AbstractRNG, l::AbstractNeuralODE)
    return (;
        model=LuxCore.initialstates(rng, l.model),
        stats=AnyWrapper(),
        multiple_shooting=false,
        training=Val(true),
    )
end

# A basic neural ODE
@concrete struct NeuralODE <: AbstractNeuralODE
    augment_dim
    model
    tspan
    solver
    kwargs
end

function NeuralODE(model, tspan, solver=Tsit5(); augment_dim=nothing, kwargs...)
    return NeuralODE(augment_dim, model, tspan, solver, kwargs)
end

function (node::NeuralODE)(x::AbstractArray{T,N}, ps, st) where {T,N}
    model = StatefulLuxLayer{true}(node.model, nothing, st.model)
    dudt = @closure (u, p, t) -> model(ArrayWithTime(u, t), p).array

    u₀ = if node.augment_dim === nothing
        x
    else
        cat(x, zeros_like(x, node.augment_dim..., size(x, N)); dims=Val(N - 1))
    end

    sol = solve(
        ODEProblem(ODEFunction{false}(dudt), u₀, node.tspan, ps),
        node.solver;
        sensealg=TrackerAdjoint(),
        node.kwargs...,
    )

    stₙ = (;
        model=model.st,
        stats=AnyWrapper(get_sol_stats(sol)),
        # stats=AnyWrapper(merge_stats(st.stats.val, get_sol_stats(sol))),
        st.multiple_shooting,
        st.training,
    )

    st.training isa Val{false} && return sol, stₙ
    return NeuralODESolution(sol.u, sol.t, get_retcode(sol)), stₙ
end

# Stabilized neural ODE: essentially a continuous relaxation of a DAE (our version)
@concrete struct StabilizedODEFunction <: Function
    augment_dim
    f
    Fg
    γ
end

SciMLBase.isinplace(::StabilizedODEFunction) = false

function (f::StabilizedODEFunction)(u, p, t)
    u_main = split_augmented_state(u, last(f.augment_dim))[1]
    correction = f.Fg(u_main, t)
    y = f.f(u, p, t)
    y_main, y_aug = split_augmented_state(y, last(f.augment_dim))
    y_main′ = y_main .- reshape(f.γ .* correction, size(y_main))
    return cat(y_main′, y_aug; dims=ndims(y) - 1)  # Tracker rule for cat doesn't support Val
end

function (f::StabilizedODEFunction{Nothing})(u, p, t)
    correction = f.Fg(u, t)
    return f.f(u, p, t) .- reshape(f.γ .* correction, size(u))
end

function StabilizedODEFunction(f, g, γ; kwargs...)
    return StabilizedODEFunction(ODEFunction(f), g, γ; kwargs...)
end

function StabilizedODEFunction(
    f::ODEFunction,
    g,
    γ;
    manifold_jacobian=nothing,
    jacobian_ad=AutoForwardDiff(),
    augment_dim=nothing,
)
    @assert !SciMLBase.isinplace(f) "StabilizedODEFunction does not support inplace \
                                     ODEFunctions."

    Fg = @closure (u, t) -> begin
        if manifold_jacobian === nothing
            J = batched_jacobian(Base.Fix2(g, t), jacobian_ad, u)
        else
            J = manifold_jacobian(u, t)
        end

        gᵤₜ = BatchedOps.reshape(ArrayInterface.aos_to_soa(g(u, t)), :, 1)
        Jᵀ = BatchedOps.adjoint(J)

        return ArrayInterface.aos_to_soa(
            batched_matmul(Jᵀ, batched_matmul(J, batched_matmul(Jᵀ, gᵤₜ)))
        )
    end

    return StabilizedODEFunction(augment_dim, f, Fg, γ)
end

@concrete struct StabilizedNeuralODE <: AbstractNeuralODE
    augment_dim
    model
    tspan
    solver
    kwargs
    g
    γ
    jacobian_ad
    manifold_jacobian
end

function StabilizedNeuralODE(
    model,
    g::G,
    γ,
    tspan,
    solver=Tsit5();
    augment_dim=nothing,
    manifold_jacobian=nothing,
    jacobian_ad=AutoForwardDiff(),
    kwargs...,
) where {G}
    return StabilizedNeuralODE(
        augment_dim, model, tspan, solver, kwargs, g, γ, jacobian_ad, manifold_jacobian
    )
end

function (node::StabilizedNeuralODE)(x::AbstractArray{T,N}, ps, st) where {T,N}
    model = StatefulLuxLayer{true}(node.model, nothing, st.model)
    dudt = @closure (u, p, t) -> model(ArrayWithTime(u, t), p).array

    u₀ = if node.augment_dim === nothing
        x
    else
        cat(x, zeros_like(x, node.augment_dim..., size(x, N)); dims=Val(N - 1))
    end

    init_g = LuxLib.Utils.remove_tracking(node.g(x, first(node.tspan)))
    constraints = @closure (u, t) -> node.g(u, t) .- init_g

    odef = StabilizedODEFunction(
        ODEFunction{false}(dudt),
        constraints,
        node.γ;
        node.jacobian_ad,
        node.manifold_jacobian,
        node.augment_dim,
    )

    sol = solve(
        ODEProblem(odef, u₀, node.tspan, ps),
        node.solver;
        sensealg=TrackerAdjoint(),
        node.kwargs...,
    )

    stₙ = (;
        model=model.st,
        stats=AnyWrapper(get_sol_stats(sol)),
        # stats=AnyWrapper(merge_stats(st.stats.val, get_sol_stats(sol))),
        st.multiple_shooting,
        st.training,
    )

    st.training isa Val{false} && return sol, stₙ
    return NeuralODESolution(sol.u, sol.t, get_retcode(sol)), stₙ
end

@concrete struct ManifoldProjectedNeuralODE <: AbstractNeuralODE
    augment_dim
    model
    tspan
    solver
    kwargs
    g
    callback_fn
end

function ManifoldProjectedNeuralODE(
    model,
    g::G,
    tspan,
    solver=Tsit5();
    projection_function=ManifoldProjection,
    jacobian_ad=AutoForwardDiff(),
    manifold_jacobian=nothing,
    projection_kwargs=(;),
    callback=nothing,
    augment_dim=nothing,
    kwargs...,
) where {G}
    callback_projection = @closure g -> projection_function(
        g; manifold_jacobian, save=true, jacobian_ad, projection_kwargs...
    )
    callback_fn = if callback === nothing
        callback_projection
    else
        @closure g -> SciMLBase.CallbackSet(callback, callback_projection(g))
    end
    return ManifoldProjectedNeuralODE(
        augment_dim, model, tspan, solver, kwargs, g, callback_fn
    )
end

function (node::ManifoldProjectedNeuralODE)(x::AbstractArray{T,N}, ps, st) where {T,N}
    model = StatefulLuxLayer{true}(node.model, nothing, st.model)
    dudt = @closure (u, p, t) -> model(ArrayWithTime(u, t), p).array

    u₀ = if node.augment_dim === nothing
        x
    else
        cat(x, zeros_like(x, node.augment_dim..., size(x, N)); dims=Val(N - 1))
    end

    init_g = LuxLib.Utils.remove_tracking(node.g(u₀, first(node.tspan)))
    constraints = @closure (u, t) -> node.g(u, t) .- init_g

    prob = ODEProblem(ODEFunction{false}(dudt), u₀, node.tspan, ps)

    sol = solve(
        prob,
        node.solver;
        callback=node.callback_fn(constraints),
        sensealg=TrackerAdjoint(),
        node.kwargs...,
    )

    stₙ = (;
        model=model.st,
        stats=AnyWrapper(get_sol_stats(sol)),
        # stats=AnyWrapper(merge_stats(st.stats.val, get_sol_stats(sol))),
        st.multiple_shooting,
        st.training,
    )

    st.training isa Val{false} && return sol, stₙ
    # Run some cleanups like storing only the last time-steps and if saveat is present then
    # only save those time-steps
    return NeuralODESolution(unique_points(sol; node.kwargs...)..., get_retcode(sol)), stₙ
end

@concrete struct MassMatrixNeuralODE <: AbstractNeuralODE
    augment_dim
    model
    tspan
    solver
    g
    nconstraints
    nstates
    kwargs
end

function MassMatrixNeuralODE(
    model,
    g::G,
    tspan,
    solver=Rosenbrock23(; autodiff=false);
    nconstraints::Int,
    nstates::Int,
    augment_dim=nothing,
    kwargs...,
) where {G}
    return MassMatrixNeuralODE(
        augment_dim, model, tspan, solver, g, nconstraints, nstates, kwargs
    )
end

function (node::MassMatrixNeuralODE)(x::AbstractArray{T,2}, ps, st) where {T}
    @assert node.nstates == size(x, 1) "State dimension mismatch"
    x = vcat(x, zeros_like(x, node.nconstraints, size(x, 2)))
    N, B = size(x)
    @assert N == node.nstates + node.nconstraints "State and constraint dimensions"
    model = StatefulLuxLayer{true}(node.model, nothing, st.model)

    dudt = @closure (u, p, t) -> begin
        u = reshape(u, N + ifelse(node.augment_dim === nothing, 0, node.augment_dim), B)
        u_main, _ = split_augmented_state(u, node.augment_dim)
        y = model(ArrayWithTime(u, t), p).array
        y_main, y_aug = split_augmented_state(y, node.augment_dim)
        cons = node.g(u_main, t)
        return vec(vcat(y_main, cons, y_aug))
    end

    u₀ = if node.augment_dim === nothing
        vec(x)
    else
        vec(vcat(x, zeros_like(x, node.augment_dim..., size(x, 2))))
    end

    mass_matrix = @ignore_derivatives begin
        sz = N + ifelse(node.augment_dim === nothing, 0, node.augment_dim)
        mass_matrix_batched = zeros(Float32, sz, sz, B)
        @inbounds for k in 1:B
            for i in
                1:(node.nstates + ifelse(node.augment_dim === nothing, 0, node.augment_dim))
                if i <= node.nstates
                    mass_matrix_batched[i, i, k] = 1
                else
                    mass_matrix_batched[i + node.nconstraints, i + node.nconstraints, k] = 1
                end
            end
        end
        batched_3d_to_matrix(mass_matrix_batched)
    end

    prob = ODEProblem(ODEFunction{false}(dudt; mass_matrix), u₀, node.tspan, ps)

    sol = solve(
        prob,
        node.solver;
        sensealg=InterpolatingAdjoint(; autojacvec=AutoZygote()),
        node.kwargs...,
    )

    stₙ = (;
        model=model.st,
        stats=AnyWrapper(get_sol_stats(sol)),
        st.multiple_shooting,
        st.training,
    )

    if st.training isa Val{false}
        @set! sol.u = [reshape(u, :, B)[1:(node.nstates), :] for u in sol.u]
        return sol, stₙ
    end

    return (
        NeuralODESolution(
            [reshape(u, :, B)[1:(node.nstates), :] for u in sol.u], sol.t, get_retcode(sol)
        ),
        stₙ,
    )
end
