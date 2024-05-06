struct TwoBodyProblem{T} <: AbstractDynamicalSystem{T} end

function initial_conditions(rng::AbstractRNG, ::TwoBodyProblem{T}, N::Int) where {T}
    e = (1 // 2) .+ (rand(rng, T, N) ./ 5)  # eccentricity drawn from [0.5, 0.7]
    return (stack((1 .- e, zeros(T, N), zeros(T, N), sqrt.((1 .+ e) ./ (1 .- e))); dims=1))
end

function (::TwoBodyProblem)(u::AbstractMatrix, p, t)
    q1, q2, p1, p2 = eachrow(u)
    return stack(
        (p1, p2, -q1 ./ (q1 .^ 2 .+ q2 .^ 2) .^ (3 / 2),
            -q2 ./ (q1 .^ 2 .+ q2 .^ 2) .^ (3 / 2));
        dims=1)
end

function hamiltonian(::TwoBodyProblem, u::AbstractMatrix{T}) where {T}
    q1, q2, p1, p2 = eachrow(u)
    return @. T(1 // 2) * (p1^2 + p2^2) - T(1) / sqrt(q1^2 + q2^2)
end

function constraints(::TwoBodyProblem, u::AbstractMatrix, t)
    q1, q2, p1, p2 = eachrow(u)
    return reshape(q1 .* p2 .- q2 .* p1, 1, :)
end

function constraints_jacobian(::TwoBodyProblem, u::AbstractMatrix, t)
    q1, q2, p1, p2, us... = eachrow(u)
    return reshape(stack((p2, -p1, -q2, q1, zero.(us)...); dims=1), 1, 4 + length(us), :)
end

function ProblemSetup(::Type{TwoBodyProblem}, rng::AbstractRNG, ::Type{T},
        N::Union{Int, Nothing}) where {T <: AbstractFloat}
    N = ifelse(N === nothing, 40, N)
    tb = TwoBodyProblem{T}()
    u₀ = initial_conditions(rng, tb, N)
    H = hamiltonian(tb, u₀)
    Δt = 0.1
    period = maximum(@. 2π * (2 * abs(H))^(-3 / 2)) * 2 + Δt
    p = nothing
    tspan = (0.0, period)
    tspan_target = (0.0, 150.0)
    u₀_test = initial_conditions(rng, tb, 64)
    return ProblemSetup(tb, rng, u₀, p, tspan, Δt, tspan_target, u₀_test)
end
