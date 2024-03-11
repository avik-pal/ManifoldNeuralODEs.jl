struct TwoBodyProblem{T} end

function (::TwoBodyProblem)(u, p, t)
    q₁, q₂, p₁, p₂ = u
    return [p₁, p₂, -q₁ / (q₁^2 + q₂^2)^(3 / 2), -q₂ / (q₁^2 + q₂^2)^(3 / 2)]
end

function hamiltonian(::TwoBodyProblem, u)
    q₁, q₂, p₁, p₂ = u
    return (1 // 2) * (p₁^2 + p₂^2) - 1 / sqrt(q₁^2 + q₂^2)
end

function initial_conditions(::TwoBodyProblem{T}) where {T}
    e = 0.5 + 0.2 * rand()  # eccentricity drawn from [0.5, 0.7]
    return T[1 - e, 0, 0, sqrt((1 + e) / (1 - e))]
end
