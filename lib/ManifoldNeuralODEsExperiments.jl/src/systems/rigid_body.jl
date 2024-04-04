struct RobotArm{T} <: AbstractDynamicalSystem{T} end

function initial_conditions(rng::AbstractRNG, ::RobotArm{T}, N::Int) where {T}
    θ₀ = rand(rng, T, N)
    @. θ₀ = π / 4 + π / 8 * θ₀
    return stack((θ₀, -θ₀, θ₀); dims=1)
end

function endpoint(::RobotArm, u::AbstractMatrix, t)
    θ₁, θ₂, θ₃ = eachrow(u)
    return stack((@.(cos(θ₁) + cos(θ₂) + cos(θ₃)), @.(sin(θ₁) + sin(θ₂) + sin(θ₃))); dims=1)
end

function pose(::RobotArm, u::AbstractMatrix{T}, t) where {T}
    return stack(
        (fill_like(u, T(sin(2π * t) / (2π)), size(u, 2)), zeros_like(u, size(u, 2)));
        dims=1)
end

function dpose(::RobotArm, u::AbstractMatrix{T}, t) where {T}
    return stack(
        (fill_like(u, T(-cos(2π * t)), size(u, 2)), zeros_like(u, size(u, 2))); dims=1)
end

function (ra::RobotArm)(u::AbstractMatrix, p, t)
    θ₁, θ₂, θ₃ = eachrow(u)
    sθ₁, sθ₂, sθ₃ = sin.(θ₁), sin.(θ₂), sin.(θ₃)
    cθ₁, cθ₂, cθ₃ = cos.(θ₁), cos.(θ₂), cos.(θ₃)
    sθ = stack((sθ₁, sθ₂, sθ₃); dims=1)
    cθ = stack((cθ₁, cθ₂, cθ₃); dims=1)
    G = UniformBlockDiagonalOperator(stack((sθ, cθ); dims=2))
    return G' * ((G * G') \ dpose(ra, u, t))
end
