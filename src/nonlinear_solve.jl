abstract type AbstractBatchedNonlinearAlgorithm <: AbstractSimpleNonlinearSolveAlgorithm end

const BatchedNonlinearSolution{T,N,uType,R,P,O,uType2,S,Tr} = SciMLBase.NonlinearSolution{
    T,
    N,
    uType,
    R,
    P,
    <:AbstractBatchedNonlinearAlgorithm,
    O,
    uType2,
    S,
    Tr,
}

@concrete struct SingleFactorizeBatchedNewtonRaphson <: AbstractBatchedNonlinearAlgorithm
    approximate_jacobian
end

function SciMLBase.__solve(
    prob::ImmutableNonlinearProblem,
    alg::SingleFactorizeBatchedNewtonRaphson,
    args...;
    abstol=default_abstol(eltype(prob.u0)),
    maxiters=100,
    kwargs...,
)
    @assert !SciMLBase.isinplace(prob) "`SingleFactorizeBatchedNewtonRaphson` does not \
                                        support inplace problems."
    λ = copy(prob.u0)
    λ_old = copy(prob.u0)
    J = alg.approximate_jacobian(λ, prob.p)

    f = Base.Fix2(prob.f, prob.p)
    J_fact = BatchedOps.factorize(J)

    internal_solve_failed = true
    fλ = f(λ)
    fλ_old = copy(fλ)

    iters = 0
    for _ = 1:maxiters
        iters += 1
        if maximum(abs, fλ) < abstol
            internal_solve_failed = false
            break
        end

        δλ = BatchedOps.ldiv!!(J_fact, fλ)
        copyto!(λ_old, λ)
        axpy!(-1, δλ, λ)

        copyto!(fλ_old, fλ)
        fλ = f(λ)
        if any(!isfinite, fλ) || any(!isfinite, λ)
            internal_solve_failed = true
            λ = λ_old
            fλ = fλ_old
            break
        end
    end

    retcode = internal_solve_failed ? ReturnCode.ConvergenceFailure : ReturnCode.Success
    return SciMLBase.build_solution(
        prob,
        alg,
        λ,
        fλ;
        retcode,
        stats=SciMLBase.NLStats(iters, 1, 1, 1, iters),
    )
end

@kwdef @concrete struct BatchedNewtonRaphson <: AbstractBatchedNonlinearAlgorithm
    jacobian_ad = AutoForwardDiff()
end

function SciMLBase.__solve(
    prob::ImmutableNonlinearProblem,
    alg::BatchedNewtonRaphson,
    args...;
    abstol=default_abstol(eltype(prob.u0)),
    maxiters=100,
    kwargs...,
)
    @assert !SciMLBase.isinplace(prob) "`BatchedNewtonRaphson` does not support inplace \
                                        problems."

    λ = copy(prob.u0)
    λ_old = copy(prob.u0)
    f = Base.Fix2(prob.f, prob.p)

    internal_solve_failed = true
    fλ = f(λ)
    fλ_old = copy(fλ)

    iters = 0
    for _ = 1:maxiters
        iters += 1
        if maximum(abs, fλ) < abstol
            internal_solve_failed = false
            break
        end

        J = batched_jacobian(f, alg.jacobian_ad, λ)
        J_fact = BatchedOps.factorize(J)
        δλ = BatchedOps.ldiv!!(J_fact, fλ)
        copyto!(λ_old, λ)
        axpy!(-1, δλ, λ)

        copyto!(fλ_old, fλ)
        fλ = f(λ)
        if any(!isfinite, fλ) || any(!isfinite, λ)
            internal_solve_failed = true
            λ = λ_old
            fλ = fλ_old
            break
        end
    end

    retcode = internal_solve_failed ? ReturnCode.ConvergenceFailure : ReturnCode.Success
    return SciMLBase.build_solution(
        prob,
        alg,
        λ,
        fλ;
        retcode,
        stats=SciMLBase.NLStats(iters, iters - 1, iters - 1, iters - 1, iters),
    )
end

# Define custom AD for batched solvers
function SciMLSensitivity.SteadyStateAdjointProblem(
    sol::BatchedNonlinearSolution,
    sensealg::SciMLSensitivity.SteadyStateAdjoint,
    alg,
    dgdu::DG1=nothing,
    dgdp::DG2=nothing,
    g::G=nothing;
    kwargs...,
) where {DG1,DG2,G}
    @assert sol.prob isa ImmutableNonlinearProblem
    (; f, p, u0) = sol.prob
    f = SciMLBase.ODEFunction(f)

    @assert !SciMLBase.isinplace(sol.prob) "Adjoint for Batched Problems does not support \
                                            inplace problems."
    @assert ndims(u0) == 2 "u0 must be a matrix."
    @assert dgdu !== nothing "`dgdu` must be specified. Automatic differentiation is not \
                              currently implemented for this part."
    @assert sensealg.autojacvec isa ZygoteVJP

    dgdu === nothing &&
        dgdp === nothing &&
        g === nothing &&
        error("Either `dgdu`, `dgdp`, or `g` must be specified.")

    needs_jac = ifelse(
        SciMLBase.has_adjoint(f),
        false,
        ifelse(
            sensealg.linsolve === nothing,
            size(u0, 1) ≤ 50,
            SciMLSensitivity.__needs_concrete_A(sensealg.linsolve),
        ),
    )

    p === SciMLBase.NullParameters() && error(
        "Your model does not have parameters, and thus it is impossible to calculate \
         the derivative of the solution with respect to the parameters. Your model \
         must have parameters to use parameter sensitivity calculations!",
    )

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

    res, pb_f = Zygote.pullback(@closure(p -> vec(f(y, p, nothing))), p)

    if !needs_jac # Construct an operator and use Jacobian-Free Linear Solve
        error("iterative nonlinear solver not implemented yet")
    else
        # @. J = ifelse(isnan(J), false, J) # safeguard against NaNs
        λ = try
            -BatchedOps.ldiv!!(
                BatchedOps.lu!(BatchedOps.adjoint(J)),
                reshape(dgdu_val, size(u0)),
            )
        catch err
            display(y)
            @show any(isnan, y)
            display(J)
            @show any(isnan, J)
            display(sol.u)
            @show any(isnan, sol.u)
            rethrow()
            @error "Failed to solve the linear system. Returning a dummy solution." err
            tmp = similar(res)
            fill!(tmp, -1)
            tmp
        end
    end

    ∂p = only(pb_f(λ))

    ∂p === nothing &&
        !sensealg.autojacvec.allow_nothing &&
        throw(SciMLSensitivity.ZygoteVJPNothingError())

    if g !== nothing || dgdp !== nothing
        error("Not implemented yet")
    else
        return ∂p
    end
end
