@kwdef @concrete struct DCDCConverter{T} <: AbstractDynamicalSystem{T}
    C₁::T = 0.1
    C₂::T = 0.2
    L₃::T = 0.5
    period::T = 3.0
    μ::T = 0.5
end

@inline function Adapt.adapt_structure(to, dc::DCDCConverter)
    return DCDCConverter(to(dc.C₁), to(dc.C₂), to(dc.L₃), to(dc.period), to(dc.μ))
end

function initial_conditions(rng::AbstractRNG, ::DCDCConverter{T}, N::Int) where {T}
    return rand(rng, T, 3, N)
end

function (dc::DCDCConverter)(u::AbstractMatrix{T}, p, t) where {T}
    V₁, V₂, I₃ = eachrow(u)
    (; C₁, C₂, L₃, period, μ) = dc
    s = T((t % period) ≥ μ * period)

    return stack(
        (((1 .- s) .* I₃) ./ C₁, (s .* I₃) ./ C₂, (-(1 .- s) .* V₁ .- s .* V₂) / L₃);
        dims=1)
end

@inline function constraints(dc::DCDCConverter, u::AbstractMatrix{T}, t) where {T}
    V₁, V₂, I₃ = eachrow(u)
    (; C₁, C₂, L₃) = dc
    return reshape(T(1 // 2) .* (C₁ .* V₁ .^ 2 .+ C₂ .* V₂ .^ 2 .+ L₃ .* I₃ .^ 2), 1, :)
end

@inline function constraints_jacobian(dc::DCDCConverter, u::AbstractMatrix{T}, t) where {T}
    V₁, V₂, I₃, us... = eachrow(u)
    (; C₁, C₂, L₃) = dc
    return reshape(
        stack((C₁ .* V₁, C₂ .* V₂, L₃ .* I₃, zero.(us)...); dims=1), 1, 3 + length(us), :)
end

function ProblemSetup(::Type{DCDCConverter}, rng::AbstractRNG, ::Type{T},
        N::Union{Int, Nothing}) where {T <: AbstractFloat}
    N = ifelse(N === nothing, 40, N)
    ra = DCDCConverter()
    u₀ = initial_conditions(rng, ra, N)
    p = nothing
    tspan = (0.0, 15.0)
    Δt = 0.1
    tspan_target = (0.0, 80.0)
    u₀_test = initial_conditions(rng, ra, 64)
    return ProblemSetup(ra, rng, u₀, p, tspan, Δt, tspan_target, u₀_test)
end
