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
    correction = f.Fg(u, p, t)
    return f.f(u, p, t) .- reshape(f.γ .* correction, size(u))
end

function (f::StabilizedODEFunction{false})(u, p, t) # Augmented version
    _, u_non_augment = _split_augmented_state(u, last(f.augment_dim); copy=Val(true))
    correction = f.Fg(u_non_augment, p, t)
    y = f.f(u, p, t)
    y_main, y_aug = _split_augmented_state(y, last(f.augment_dim); copy=Val(true))
    y_main′ = y_main .- reshape(f.γ .* correction, size(y_main))
    return cat(y_main′, y_aug; dims=Val(ndims(u) - 1))
end

function StabilizedODEFunction(f::F, g::G, γ; kwargs...) where {F, G}
    return StabilizedODEFunction(ODEFunction(f), g, γ; kwargs...)
end

# TODO: Implement a version using linear solve
function StabilizedODEFunction(odef::ODEFunction, g::G, γ; manifold_jacobian::MJ=nothing,
        jacobian_ad=AutoForwardDiff(), augment_dim=nothing) where {G, MJ}
    iip = isinplace(odef)
    @assert !iip "Support for inplace StabilizedODEFunction is not yet implemented."
    Fg = @closure (u, p, t) -> begin
        if manifold_jacobian === nothing  # use AD to compute this Jacobian
            gᵤ_model = StatefulLuxLayer{true}(
                Lux.WrappedFunction(Base.Fix2(g, t)), NamedTuple(), NamedTuple())
            J = Lux.batched_jacobian(gᵤ_model, jacobian_ad, u)
        else
            J = manifold_jacobian(u, t)
        end
        gut = g(u, t)
        return ArrayInterface.aos_to_soa(permutedims(J, (2, 1, 3)) ⊠
                                         (batched_pinv(J ⊠ permutedims(J, (2, 1, 3))) ⊠
                                          reshape(gut, 1, size(gut)...)))
    end
    return StabilizedODEFunction{iip}(odef, Fg, γ, augment_dim)
end

# Hamiltonian Function
@kwdef @concrete struct HamiltonianNN <: AbstractExplicitContainerLayer{(:model,)}
    model
    gradient_ad = AutoZygote()
end

function (hnn::HamiltonianNN{M, <:AutoZygote})(x, ps, st) where {M}
    model = StatefulLuxLayer{true}(hnn.model, ps, st)
    ℋ = only(Zygote.gradient(sum ∘ model, x))
    dp, dq = _split_augmented_state(ℋ, size(ℋ, ndims(ℋ) - 1) ÷ 2)
    return cat(dq, -dp; dims=Val(ndims(x) - 1)), model.st
end

function (hnn::HamiltonianNN{M, <:AutoForwardDiff})(x, ps, st) where {M}
    model = StatefulLuxLayer{true}(hnn.model, ps, st)
    ℋ = ForwardDiff.gradient(sum ∘ model, x)
    dp, dq = _split_augmented_state(ℋ, size(ℋ, ndims(ℋ) - 1) ÷ 2)
    return cat(dq, -dp; dims=Val(ndims(x) - 1)), model.st
end
