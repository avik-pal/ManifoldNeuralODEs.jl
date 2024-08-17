abstract type AbstractBatchedNonlinearAlgorithm <: AbstractSimpleNonlinearSolveAlgorithm end

const BatchedNonlinearSolution{T, N, uType, R, P, O, uType2, S, Tr} = SciMLBase.NonlinearSolution{
    T, N, uType, R, P, <:AbstractBatchedNonlinearAlgorithm, O, uType2, S, Tr}

@concrete struct SingleFactorizeBatchedNewtonRaphson
    approximate_jacobian
end

function SciMLBase.__solve(prob::NonlinearProblem,
        alg::SingleFactorizeBatchedNewtonRaphson, args...; kwargs...)
    λ = copy(prob.u0)
    J = alg.approximate_jacobian(λ, prob.p)
    λₛ, fλₛ, internal_solve_failed = solve_with_batched_newton_raphson(
        Base.Fix2(prob.f, prob.p), λ, J; kwargs...)
    retcode = internal_solve_failed ? ReturnCode.ConvergenceFailure : ReturnCode.Success
    return SciMLBase.build_solution(prob, alg, λₛ, fλₛ; retcode)
end

function solve_with_batched_newton_raphson(
        f::F, λ::AbstractArray{T}, J; abstol=default_abstol(T),
        maxiters=100, kwargs...) where {F, T}
    JJᵀ_fact = BatchedOps.cholesky!(batched_matmul(J, BatchedOps.adjoint(J)))

    internal_solve_failed = true
    fλ = f(λ)
    for _ in 1:maxiters
        if maximum(abs, fλ) < abstol
            internal_solve_failed = false
            break
        end

        ldiv!(JJᵀ_fact, fλ)
        axpy!(-1, fλ, λ)
        fλ = f(λ)
    end

    return λ, fλ, internal_solve_failed
end

# Define custom AD for batched solvers
