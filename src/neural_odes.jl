# A basic neural ODE
@concrete struct NeuralODE <: LuxCore.AbstractExplicitContainerLayer{(:model,)}
    augment_dim
    model
    tspan
    solver
    kwargs
end

function NeuralODE(model, tspan, solver; augment_dim=nothing, kwargs...)
    return NeuralODE(augment_dim, model, tspan, solver, kwargs)
end

function LuxCore.initialstates(rng::AbstractRNG, l::NeuralODE)
    return (; model=LuxCore.initialstates(rng, l.model), stats=AnyWrapper(nothing))
end

function (node::NeuralODE)(x::AbstractArray{T, N}, ps, st) where {T, N}
    stateless_model = LuxCore.statelength(node.model) == 0

    if stateless_model
        dudt = @closure (u, p, t) -> stateless_apply_with_zygote_grad(
            node.model, ArrayAndTime(u, t), p).array
    else
        model = StatefulLuxLayer{true}(node.model, nothing, st.model)
        dudt = @closure (u, p, t) -> model(ArrayAndTime(u, t), p).array
    end

    u₀ = node.augment_dim === nothing ? x :
         cat(x, zeros_like(x, node.augment_dim..., size(x, N)); dims=Val(N - 1))

    sol = solve(ODEProblem(ODEFunction{false}(dudt), u₀, ps, node.tspan),
        node.solver; sensealg=InterpolatingAdjoint(autojacvec=ZygoteVJP()), node.kwargs...)

    stats = AnyWrapper(sol.stats)
    stₙ = stateless_model ? (; st.model, stats) : (; model=model.states, stats)

    return sol, stₙ
end

# Stabilized neural ODE: essentially a continuous relaxation of a DAE (our version)
