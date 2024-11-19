@testsnippet TwoBodyProblemSnippet begin
    using Random, StableRNGs

    function initial_conditions(rng::AbstractRNG, ::Type{T}, N::Int) where {T}
        e = (1 // 2) .* (rand(rng, T, N) ./ 5) # eccentricity drawn from [0.5, 0.7]
        return stack(
            (1 .- e, zeros(T, N), zeros(T, N), sqrt.((1 .+ e) ./ (1 .- e)));
            dims=1,
        )
    end

    function dynamics(u, _, __)
        q1, q2, p1, p2 = eachrow(u)
        denom = (q1 .^ 2 .+ q2 .^ 2) .^ (3 // 2)
        return stack((p1, p2, -q1 ./ denom, -q2 ./ denom); dims=1)
    end

    function hamiltonian(u::AbstractArray{T,2}) where {T}
        q1, q2, p1, p2 = eachrow(u)
        return @. T(1 // 2) * (p1^2 + p2^2) + T(1) / sqrt(q1^2 + q2^2)
    end

    function constraints(u, _)
        q1, q2, p1, p2 = eachrow(u)
        return reshape(q1 .* p2 .- q2 .* p1, 1, :)
    end

    function constraints_jacobian(u, _)
        q1, q2, p1, p2 = eachrow(u)
        return reshape(stack((p2, -p1, -q2, q1); dims=1), 1, 4, :)
    end

    function problem_setup()
        rng = StableRNG(1234)

        u₀ = initial_conditions(rng, Float64, 10)
        H = hamiltonian(u₀)
        Δt = 0.1

        period = maximum(@. 2π * (2 * abs(H))^(-3 / 2)) * 2 + Δt
        tspan = (0.0, period)

        constraints_corrected = (u, t) -> constraints(u, t) .- constraints(u₀, 0.0)

        return (u₀, H, Δt, tspan, constraints_corrected)
    end
end

# Here we are exclusively testing our solver's ability to handle the constraints
# and the manifold jacobian. We are not using the neural ode machinery here.
@testitem "Two Body Problem: SimpleManifoldProjection" setup = [TwoBodyProblemSnippet] begin
    using OrdinaryDiffEq

    (u₀, H, Δt, tspan, constraints_corrected) = problem_setup()

    @testset "$(manifold_jacobian)" for manifold_jacobian in (nothing, constraints_jacobian)
        prob = ODEProblem(dynamics, u₀, tspan, nothing)
        sol = solve(
            prob,
            Vern9();
            abstol=1e-9,
            reltol=1e-9,
            callback=SimpleManifoldProjection(
                constraints_corrected;
                save=false,
                manifold_jacobian,
            ),
            saveat=Δt,
        )

        @test maximum(Base.Fix1(maximum, abs), constraints_corrected.(sol.u, sol.t)) < 1e-9
    end
end

@testitem "Two Body Problem: ManifoldProjection" setup = [TwoBodyProblemSnippet] begin
    using OrdinaryDiffEq

    (u₀, H, Δt, tspan, constraints_corrected) = problem_setup()

    @testset "$(manifold_jacobian)" for manifold_jacobian in (nothing, constraints_jacobian)
        prob = ODEProblem(dynamics, u₀, tspan, nothing)
        sol = solve(
            prob,
            Vern9();
            abstol=1e-9,
            reltol=1e-9,
            callback=ManifoldProjection(
                constraints_corrected;
                save=false,
                manifold_jacobian,
            ),
            saveat=Δt,
        )

        @test maximum(Base.Fix1(maximum, abs), constraints_corrected.(sol.u, sol.t)) < 1e-9
    end
end

@testitem "Two Body Problem: ManifoldProjection (Robust)" setup = [TwoBodyProblemSnippet] begin
    using OrdinaryDiffEq

    (u₀, H, Δt, tspan, constraints_corrected) = problem_setup()

    @testset "$(manifold_jacobian)" for manifold_jacobian in (nothing, constraints_jacobian)
        prob = ODEProblem(dynamics, u₀, tspan, nothing)
        sol = solve(
            prob,
            Vern9();
            abstol=1e-9,
            reltol=1e-9,
            callback=ManifoldProjection(
                constraints_corrected;
                save=false,
                single_factorize=false,
                manifold_jacobian,
            ),
            saveat=Δt,
        )

        @test maximum(Base.Fix1(maximum, abs), constraints_corrected.(sol.u, sol.t)) < 1e-9
    end
end
