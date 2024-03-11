# Stabilized Neural ODE Implementation based off
# https://github.com/white-alistair/Stabilized-Neural-Differential-Equations
# This is essentially a continuous relaxation of the original Neural ODE formulation
@concrete struct StabilizedODEFunction{iip, A} <: Function
    f
    Fg
    γ
    augment_dim::A
end

SciMLBase.isinplace(::StabilizedODEFunction{iip}) where {iip} = iip

function (f::StabilizedODEFunction{false, Nothing})(u, p, t)
    F, g = f.Fg(u, p, t)
    return f.f(u, p, t) .- reshape(f.γ .* _unwrap_batched_array(F * g), size(u))
end

function (f::StabilizedODEFunction{false})(u, p, t) # Augmented version
    _, u_non_augment = _split_augmented_state(u, last(f.augment_dim); copy = Val(true))
    F, g = f.Fg(u_non_augment, p, t)
    y = f.f(u, p, t)
    y_main, y_aug = _split_augmented_state(y, last(f.augment_dim); copy = Val(true))
    y_main′ = y_main .- reshape(f.γ .* _unwrap_batched_array(F * g), size(y_main))
    return cat(y_main′, y_aug; dims=Val(ndims(u) - 1))
end

function StabilizedODEFunction(f::F, g::G, γ; kwargs...) where {F, G}
    return StabilizedODEFunction(ODEFunction(f), g, γ; kwargs...)
end

function StabilizedODEFunction(odef::ODEFunction, g::G, γ; manifold_jacobian::MJ=nothing,
        jacobian_ad=AutoForwardDiff(), augment_dim=nothing) where {G, MJ}
    iip = isinplace(odef)
    @assert !iip "Support for inplace StabilizedODEFunction is not yet implemented."
    Fg = @closure (u, p, t) -> begin
        if manifold_jacobian === nothing  # use AD to compute this Jacobian
            gᵤₚ = @closure (u, p) -> g(u, p, t)
            J = batched_jacobian(jacobian_ad, gᵤₚ, u, p)
        else
            J = _wrap_batched_array(manifold_jacobian(u, p, t))
        end
        return J' * batched_pinv(J * J'), g(u, p, t)
    end
    return StabilizedODEFunction{iip}(odef, Fg, γ, augment_dim)
end

@concrete struct StabilizedNeuralODE{G} <: AbstractManifoldNeuralODE
    model
    g::G
    γ
    tspan
    jacobian_ad
    manifold_jacobian
    augment_dim
    args
    kwargs
end

function StabilizedNeuralODE(model, g::G, γ, tspan, args...; augment_dim=nothing,
        jacobian_ad=AutoForwardDiff(), manifold_jacobian=nothing, kwargs...) where {G}
    return StabilizedNeuralODE(
        model, g, γ, tspan, jacobian_ad, manifold_jacobian, augment_dim, args, kwargs)
end

function (node::StabilizedNeuralODE{G})(x::AbstractArray{T, N}, ps, st) where {G, T, N}
    model = StatefulLuxLayer(node.model, nothing, st)

    dudt(u, p, t) = model(u, p)

    u0 = node.augment_dim === nothing ? x :
         cat(x, zeros_like(x, node.augment_dim..., size(x, N)); dims=Val(N - 1))

    ff = StabilizedODEFunction(ODEFunction{false}(dudt), node.g, node.γ; node.augment_dim,
        node.manifold_jacobian, node.jacobian_ad)
    prob = ODEProblem(ff, u0, node.tspan, ps; node.kwargs...)

    return solve(prob, node.args...; node.kwargs...), model.st
end
