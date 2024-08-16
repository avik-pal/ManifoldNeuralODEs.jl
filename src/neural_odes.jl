# A basic neural ODE
@concrete struct NeuralODE <: LuxCore.AbstractExplicitContainerLayer{(:model,)}
    augment_dim
    model
    tspan
    solver
    kwargs
end

function NeuralODE(model, tspan, solver=Tsit5(); augment_dim=nothing, kwargs...)
    return NeuralODE(augment_dim, model, tspan, solver, kwargs)
end

function LuxCore.initialstates(rng::AbstractRNG, l::NeuralODE)
    return (; model=LuxCore.initialstates(rng, l.model), stats=AnyWrapper())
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
@concrete struct StabilizedODEFunction{iip, A} <: Function
    f
    Fg
    γ
    augment_dim::A
end

SciMLBase.isinplace(::StabilizedODEFunction{iip}) where {iip} = iip

function (f::StabilizedODEFunction{false, Nothing})(u, p, t)
    correction = f.Fg(u, t)
    return f.f(u, p, t) .- reshape(f.γ * correction, size(u))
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
            J = batched_jacobian(gᵤ, jacobian_ad, u)
        else
            J = manifold_jacobian(u, t)
        end

        Jᵀ = BatchedOps.adjoint(J)
        return ArrayInterface.aos_to_soa(batched_matmul(
            batched_matmul(Jᵀ, batched_matmul(J, Jᵀ)), g(u, t)))
    end

    return StabilizedODEFunction{false}(f, Fg, γ, augment_dim)
end
