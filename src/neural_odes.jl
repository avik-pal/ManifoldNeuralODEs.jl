abstract type AbstractNeuralODE <: LuxCore.AbstractExplicitContainerLayer{(:model,)} end

function LuxCore.initialstates(rng::AbstractRNG, l::AbstractNeuralODE)
    return (; model=LuxCore.initialstates(rng, l.model), stats=AnyWrapper())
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

function (node::NeuralODE)(x::AbstractArray{T, N}, ps, st) where {T, N}
    stateless_model = LuxCore.statelength(node.model) == 0

    model = StatefulLuxLayer{true}(node.model, nothing, st.model)
    if stateless_model
        dudt = @closure (u, p, t) -> stateless_apply_with_zygote_grad(
            node.model, ArrayWithTime(u, t), p).array
    else
        dudt = @closure (u, p, t) -> model(ArrayWithTime(u, t), p).array
    end

    u₀ = node.augment_dim === nothing ? x :
         cat(x, zeros_like(x, node.augment_dim..., size(x, N)); dims=Val(N - 1))

    # Default to Discrete Sensitivities
    sol = solve(ODEProblem(ODEFunction{false}(dudt), u₀, node.tspan, ps),
        node.solver; sensealg=TrackerAdjoint(), node.kwargs...)

    stats = sol isa AbstractArray ? AnyWrapper() : AnyWrapper(sol.stats)
    stₙ = stateless_model ? (; st.model, stats) : (; model=model.states, stats)

    return sol, stₙ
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

function StabilizedODEFunction(f::ODEFunction, g, γ; manifold_jacobian=nothing,
        jacobian_ad=AutoForwardDiff(), augment_dim=nothing)
    iip = SciMLBase.isinplace(f)
    @assert !iip "StabilizedODEFunction does not support inplace ODEFunctions."

    Fg = @closure (u, t) -> begin
        if manifold_jacobian === nothing
            # TODO: Lux will support AD through batched jacobian in the general case
            gᵤ = StatefulLuxLayer{true}(ManifoldLayer(g), nothing, (; t))
            J = BatchedOps.jacobian(gᵤ, jacobian_ad, u)
        else
            J = manifold_jacobian(u, t)
        end

        gᵤₜ = BatchedOps.reshape(ArrayInterface.aos_to_soa(g(u, t)), :, 1)
        Jᵀ = BatchedOps.adjoint(J)

        return ArrayInterface.aos_to_soa(BatchedOps.matmul(
            Jᵀ, BatchedOps.matmul(J, BatchedOps.matmul(Jᵀ, gᵤₜ))))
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

function StabilizedNeuralODE(model, g::G, γ, tspan, solver=Tsit5(); augment_dim=nothing,
        manifold_jacobian=nothing, jacobian_ad=AutoForwardDiff(), kwargs...) where {G}
    return StabilizedNeuralODE(
        augment_dim, model, tspan, solver, kwargs, g, γ, jacobian_ad, manifold_jacobian)
end

function (node::StabilizedNeuralODE)(x::AbstractArray{T, N}, ps, st) where {T, N}
    stateless_model = LuxCore.statelength(node.model) == 0

    model = StatefulLuxLayer{true}(node.model, nothing, st.model)
    if stateless_model
        dudt = @closure (u, p, t) -> stateless_apply_with_zygote_grad(
            node.model, ArrayWithTime(u, t), p).array
    else
        dudt = @closure (u, p, t) -> model(ArrayWithTime(u, t), p).array
    end

    u₀ = node.augment_dim === nothing ? x :
         cat(x, zeros_like(x, node.augment_dim..., size(x, N)); dims=Val(N - 1))

    odef = StabilizedODEFunction(
        ODEFunction{false}(dudt), node.g, node.γ; node.jacobian_ad,
        node.manifold_jacobian, node.augment_dim)
    sol = solve(ODEProblem(odef, u₀, node.tspan, ps), node.solver;
        sensealg=TrackerAdjoint(), node.kwargs...)

    stats = sol isa AbstractArray ? AnyWrapper() : AnyWrapper(sol.stats)
    stₙ = stateless_model ? (; st.model, stats) : (; model=model.states, stats)

    return sol, stₙ
end
