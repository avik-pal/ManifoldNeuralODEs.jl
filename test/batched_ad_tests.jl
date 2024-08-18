@testitem "Batched Nonlinear Solve" begin
    using SciMLBase, ForwardDiff

    f(u, p) = u .* u .- p
    u0 = reshape([2.0f0, 3.0f0, 2.0f0, 3.0f0, 2.0f0, 3.0f0], 2, 3)
    p = 2.0f0

    function approx_jax(u, p)
        N, B = size(u)
        J_b = zeros(Float32, N, N, B)
        for i in 1:B
            J_b[:, :, i] .= ForwardDiff.jacobian(Base.Fix2(f, p), u[:, i])
        end
        return J_b
    end

    alg = ManifoldNeuralODEs.SingleFactorizeBatchedNewtonRaphson(approx_jax)

    sol = solve(NonlinearProblem(f, u0, p), alg)
    @test maximum(abs, sol.u .- 1.414) < 1e-3
end
