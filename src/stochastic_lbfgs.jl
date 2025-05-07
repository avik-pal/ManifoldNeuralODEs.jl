using Optimisers: Optimisers, AbstractRule
using Distributions: Distributions, Normal
using OnlineStats

# Taken from FluxOptTools.jl
@kwdef @concrete struct StochasticLBFGS <: AbstractRule
    f <: Function
    m::Int = 20         # Memory length, was ∈ [2, 54] in paper
    λ <: Real = 1.0f0   # regularizer, was ∈ [0.04, 1] in paper
    ρ::Bool = false     # Algorithm indicator
    κ <: Real = 0.5f0   # Step-length scaling factor ∈ (0,1)
    ᾱ <: Real = 1.0f0   # maximum allowed step-length ∈ (0,1)  TODO: can be function of k
    maxiters::Int = 100
end

Functors.@leaf Variance

function Optimisers.init(o::StochasticLBFGS, x::AbstractArray)
    Y = similar(x, length(x), o.m)
    fill!(Y, false)
    S = similar(x, length(x), o.m)
    fill!(S, false)
    f_old = o.f(x)
    return (;
        Y,
        S,
        x_old=copy(x),
        dx_old=zero.(x),
        iter=1,
        ξ=similar(x),
        α=o.ᾱ,
        f_old,
        σ²=OnlineStats.Variance(; weight=McclainWeight(eltype(f_old)(0.1))),
    )
end

function Optimisers.apply!(o::StochasticLBFGS, state, x::AbstractArray{T}, dx) where {T}
    update_YS!(o, state, x, dx)
    p = search_direction(o, state, dx)
    converged = false
    for _ in 1:(o.maxiters)
        @. state.ξ = x + state.α * p
        converged, fξ = acceptance_indicator(o, state, state.ξ)
        @set! state.α =
            converged * (1 / state.iter)^o.ρ * o.ᾱ + (1 - converged) * o.κ * state.α
        @set! state.iter += 1
        if converged
            @set! state.f_old = fξ
            break
        end
    end
    !converged && error("Failed to converge")
    return state, x .- state.ξ
end

function update_YS!(o::StochasticLBFGS, state, x, dx)
    (; Y, S, x_old, dx_old, iter) = state
    ind = ((iter - 1) % o.m) + 1
    if iter != 1
        fill!(view(Y, :, ind), false)
    else
        Y[:, ind] .= dx .- dx_old
    end
    S[:, ind] .= x .- x_old
    dx_old .= dx
    x_old .= x
    return nothing
end

# XXX: This is too heavily allocating
function search_direction(o::StochasticLBFGS, state, dx)
    (; Y, S) = state
    R = cholesky(Hermitian(Y' * Y + o.λ * I))
    H̄ = I
    z = (1 / o.λ) * Y * (S' * dx) + H̄ * dx
    w = R \ (Y' * z)
    p = -z + Y * w
    β = 2 * max(0, p' * dx / (dx' * dx))
    @. p -= β * dx
    return p
end

function acceptance_indicator(o::StochasticLBFGS, state, ξ)
    fξ = o.f(ξ)
    ϵ = fξ - state.f_old
    ϵ < 0 && return true, fξ
    r = rand(eltype(fξ))
    fit!(state.σ², fξ)
    var = √(value(state.σ²))
    return r < Distributions.cdf(Normal(0, var), -ϵ), fξ
end
