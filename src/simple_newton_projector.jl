# This is solving for g(u + g'(u)ᵀλ) = 0
# where g'(u) is the Jacobian of g(u) and λ is the Lagrange Multiplier
@kwdef @concrete struct SimpleNewtonRaphsonProjector <:
                        AbstractSimpleNonlinearSolveAlgorithm
    ad = AutoForwardDiff()
end

# This is not a general purpose solver, but rather a specific solver for the
# problem g(u + g'(u)ᵀλ) = 0
function SciMLBase.__solve(prob::NonlinearProblem, alg::SimpleNewtonRaphsonProjector,
        args...; abstol=nothing, maxiters=1000, kwargs...)
    @assert !isinplace(prob) "SimpleNewtonRaphsonProjector does not support inplace"

    λ = prob.f(prob.u0, prob.p)
    fill!(λ, false)

    J = if prob.f.jac === nothing
        if alg.ad isa AutoForwardDiff
            ForwardDiff.jacobian(Base.Fix2(prob.f, prob.p), prob.u0)
        else
            error("Not implemented yet.")
        end
    else
        prob.f.jac(prob.u0, prob.p)
    end

    g = @closure (λ, p) -> prob.f(reshape(vec(prob.u0) + J' * vec(λ), size(prob.u0)), p)

    JJᵀ = J * J'
    JJᵀ_fact = cholesky!(Symmetric(JJᵀ))

    abstol = _get_tolerance(abstol, eltype(λ))

    for _ in 1:maxiters
        gλ = g(λ, prob.p)

        if maximum(abs, gλ) < abstol
            y = reshape(vec(prob.u0) + J' * vec(λ), size(prob.u0))
            return SciMLBase.build_solution(prob, alg, y, gλ; retcode=ReturnCode.Success)
        end

        ldiv!(JJᵀ_fact, vec(gλ))
        axpy!(-1, gλ, λ)
    end

    y = reshape(vec(prob.u0) + J' * vec(λ), size(prob.u0))
    gλ = prob.f(y, prob.p)
    return SciMLBase.build_solution(prob, alg, y, gλ; retcode=ReturnCode.MaxIters)
end
