# Stabilized Neural ODE Implementation based off https://github.com/white-alistair/Stabilized-Neural-Differential-Equations
# This is essentially a continuous relaxation of the original Neural ODE formulation
@concrete struct StabilizedODEFunction{iip} <: Function
    f
    Fg
    γ
end

isinplace(::StabilizedODEFunction{iip}) where {iip} = iip

function (f::StabilizedODEFunction{false})(u, p, t)
    F, g = f.Fg(u, p, t)
    return f.f(u, p, t) .- reshape(f.γ .* F ⊠ reshape(g, :, 1, size(u, ndims(u))), size(u))
end

function StabilizedODEFunction(f::F, g::G, γ; kwargs...) where {F, G}
    return StabilizedODEFunction(ODEFunction(f), g, γ; kwargs...)
end

function StabilizedODEFunction(
        odef::ODEFunction, g::G, γ; jacobian_ad=AutoForwardDiff()) where {G}
    iip = isinplace(odef)
    @assert !iip "Support for inplace StabilizedODEFunction is not yet implemented."
    Fg = @closure (u, p, t) -> begin
        gᵤ = UJacobianWrapper{false}(g, t, p)
        J = batched_jacobian(jacobian_ad, gᵤ, u)
        return batched_T(J) ⊠ batched_pinv(J ⊠ batched_T(J)), g(u, p, t)
    end
    return StabilizedODEFunction{iip}(odef, Fg, γ)
end

@concrete struct StabilizedNeuralODE{G} <: AbstractManifoldNeuralODE
    model
    g::G
    γ
    tspan
    jacobian_ad
    args
    kwargs
end

function StabilizedNeuralODE(
        model, g::G, γ, tspan, args...; jacobian_ad=AutoForwardDiff(), kwargs...) where {G}
    return StabilizedNeuralODE(model, g, γ, tspan, jacobian_ad, args, kwargs)
end

function (node::StabilizedNeuralODE{G})(x, ps, st) where {G}
    model = StatefulLuxLayer(node.model, st)

    dudt(u, p, t) = model(u, p)

    ff = StabilizedODEFunction(ODEFunction{false}(dudt), node.g, node.γ; node.jacobian_ad)
    prob = ODEProblem(ff, x, node.tspan, ps; node.kwargs...)

    return solve(prob, node.args...; node.kwargs...), model.st
end
