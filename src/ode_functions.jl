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

# TODO: This can be reimplemented as a linear solve which would be more efficient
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

# Hamiltonian Function
@kwdef @concrete struct HamiltonianNN <: AbstractExplicitContainerLayer{(:model,)}
    model
    gradient_ad = AutoZygote()
end

function (hnn::HamiltonianNN)(x, ps, st)
    model = StatefulLuxLayer(hnn.model, nothing, st)
    ℋ = batched_gradient(hnn.gradient_ad, sum ∘ model, x, ps)
    dp, dq = _split_augmented_state(ℋ, size(ℋ, ndims(ℋ) - 1) ÷ 2)
    return cat(dq, -dp; dims=Val(ndims(x) - 1)), model.st
end
