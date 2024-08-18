abstract type AbstractBatchedNonlinearAlgorithm <: AbstractSimpleNonlinearSolveAlgorithm end

const BatchedNonlinearSolution{T, N, uType, R, P, O, uType2, S, Tr} = SciMLBase.NonlinearSolution{
    T, N, uType, R, P, <:AbstractBatchedNonlinearAlgorithm, O, uType2, S, Tr}

@concrete struct SingleFactorizeBatchedNewtonRaphson <: AbstractBatchedNonlinearAlgorithm
    approximate_jacobian
end

function SciMLBase.__solve(prob::ImmutableNonlinearProblem,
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
function SciMLSensitivity.SteadyStateAdjointProblem(
        sol::BatchedNonlinearSolution, sensealg::SciMLSensitivity.SteadyStateAdjoint, alg,
        dgdu::DG1=nothing, dgdp::DG2=nothing, g::G=nothing; kwargs...) where {DG1, DG2, G}
    @assert sol.prob isa ImmutableNonlinearProblem
    (; f, p, u0) = sol.prob
    f = SciMLBase.ODEFunction(f)

    @assert !SciMLBase.isinplace(sol.prob) "Adjoint for Batched Problems does not support \
                                            inplace problems."
    @assert ndims(u0)==2 "u0 must be a matrix."
    @assert dgdu!==nothing "`dgdu` must be specified. Automatic differentiation is not \
                            currently implemented for this part."
    @assert sensealg.autojacvec isa ZygoteVJP

    dgdu === nothing &&
        dgdp === nothing &&
        g === nothing &&
        error("Either `dgdu`, `dgdp`, or `g` must be specified.")

    needs_jac = ifelse(SciMLBase.has_adjoint(f),
        false,
        ifelse(sensealg.linsolve === nothing, size(u0, 1) ≤ 50,
            SciMLSensitivity.__needs_concrete_A(sensealg.linsolve)))

    p === SciMLBase.NullParameters() &&
        error("Your model does not have parameters, and thus it is impossible to calculate \
               the derivative of the solution with respect to the parameters. Your model \
               must have parameters to use parameter sensitivity calculations!")

    y = sol.u

    if needs_jac
        if SciMLBase.has_jac(f)
            error("custom jacobians are not supported yet")
        else
            uf = SciMLBase.UJacobianWrapper(f, nothing, p)
            J = batched_jacobian(uf, AutoForwardDiff(), y)
        end
    end

    if dgdp === nothing && g === nothing
        dgdu_val = similar(u0, length(u0))
        dgdp_val = nothing
    else
        dgdu_val, dgdp_val = similar(u0, length(u0)), similar(u0, length(p))
    end

    if dgdu !== nothing
        dgdu(dgdu_val, y, p, nothing, nothing)
    else
        error("Not implemented yet")
    end

    if !needs_jac # Construct an operator and use Jacobian-Free Linear Solve
        error("iterative nonlinear solver not implemented yet")
    else
        λ = BatchedOps.lu!(BatchedOps.adjoint(J)) \ reshape(dgdu_val, size(u0))
    end

    _, pb_f = Zygote.pullback(@closure(p->vec(f(y, p, nothing))), p)
    ∂p = only(pb_f(λ))

    ∂p === nothing &&
        !sensealg.autojacvec.allow_nothing &&
        throw(SciMLSensitivity.ZygoteVJPNothingError())

    if g !== nothing || dgdp !== nothing
        error("Not implemented yet")
    else
        SciMLSensitivity.recursive_neg!(∂p)
        return ∂p
    end
end
