@testitem "Batched Nonlinear Solve: Single Factorizize" begin
    using SciMLBase, ForwardDiff, Zygote

    f(u, p) = u .* u .- p
    u0 = reshape([2.0f0, 3.0f0, 2.0f0, 3.0f0, 2.0f0, 3.0f0], 2, 3)
    p = [2.0f0, 2.0f0]

    function approx_jac(u, p)
        N, B = size(u)
        J_b = similar(u, promote_type(eltype(u), eltype(p)), N, N, B)
        for i = 1:B
            J_b[:, :, i] .= ForwardDiff.jacobian(Base.Fix2(f, p), u[:, i])
        end
        return J_b
    end

    sol = solve(NonlinearProblem(f, u0, p), SingleFactorizeBatchedNewtonRaphson(approx_jac))
    @test maximum(abs, sol.u .- 1.414) < 1e-3

    function test_function(p)
        prob = NonlinearProblem(f, u0, p)
        return sum(abs2, solve(prob, SingleFactorizeBatchedNewtonRaphson(approx_jac)))
    end

    ∂p_fd = ForwardDiff.gradient(test_function, p)

    ∂p_zyg = only(Zygote.gradient(test_function, p))

    @test ∂p_zyg ≈ ∂p_fd atol = 1e-3 rtol = 1e-3
end

@testitem "Batched Nonlinear Solve: Batched Newton Raphson" begin
    using SciMLBase, ForwardDiff, Zygote

    f(u, p) = u .* u .- p
    u0 = reshape([2.0f0, 3.0f0, 2.0f0, 3.0f0, 2.0f0, 3.0f0], 2, 3)
    p = [2.0f0, 2.0f0]

    sol = solve(NonlinearProblem(f, u0, p), BatchedNewtonRaphson())
    @test maximum(abs, sol.u .- 1.414) < 1e-3

    function test_function(p)
        prob = NonlinearProblem(f, u0, p)
        return sum(abs2, solve(prob, BatchedNewtonRaphson()))
    end

    ∂p_fd = ForwardDiff.gradient(test_function, p)

    ∂p_zyg = only(Zygote.gradient(test_function, p))

    @test ∂p_zyg ≈ ∂p_fd atol = 1e-3 rtol = 1e-3
end
