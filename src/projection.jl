abstract type AbstractManifoldProjectionAlgorithm end

function (alg::AbstractManifoldProjectionAlgorithm)(integrator)
    (; u, p, t) = integrator
    return perform_affect!(integrator, alg, u, p, t)
end

# Simple Manifold Projection: Doesn't construct a NonlinearProblem so we AD through it if
# needed. Also useful for generating data
@concrete struct SimpleManifoldProjection <: AbstractManifoldProjectionAlgorithm
    g
    jacobian_ad
    manifold_jacobian
    kwargs
end

function SimpleManifoldProjection(
        g; jacobian_ad=AutoForwardDiff(), manifold_jacobian=nothing, save=true, kwargs...)
    affect! = SimpleManifoldProjection(g, jacobian_ad, manifold_jacobian, kwargs)
    return DiscreteCallback(Returns(true), affect!; save_positions=(false, save))
end

function perform_affect!(integrator, proj::SimpleManifoldProjection, u, _, t)
    λ = proj.g(u, t)
    fill!(λ, false)

    J = if proj.manifold_jacobian === nothing
        batched_jacobian(Base.Fix2(proj.g, t), proj.jacobian_ad, u)
    else
        proj.manifold_jacobian(u, t)
    end

    f = @closure λ -> proj.g(
        u .+ BatchedOps.vec(
            batched_matmul(BatchedOps.adjoint(J), BatchedOps.reshape(λ, :, 1))),
        t)

    JJᵀ_fact = BatchedOps.cholesky!(batched_matmul(J, BatchedOps.adjoint(J)))

    internal_solve_failed = true
    fλ = f(λ)

    abstol = :abstol ∈ keys(proj.kwargs) ? proj.kwargs[:abstol] : default_abstol(eltype(u))
    maxiters = :maxiters ∈ keys(proj.kwargs) ? proj.kwargs[:maxiters] : 100

    for _ in 1:maxiters
        if maximum(abs, fλ) < abstol
            internal_solve_failed = false
            break
        end

        δλ = BatchedOps.ldiv!!(JJᵀ_fact, fλ)
        axpy!(-1, δλ, λ)

        fλ = f(λ)
    end

    internal_solve_failed && SciMLBase.terminate!(integrator, ReturnCode.ConvergenceFailure)

    u′ = u .+ BatchedOps.vec(batched_matmul(
        BatchedOps.adjoint(J), BatchedOps.reshape(λ, :, 1)))
    copyto!(integrator.u, u′)
    return
end
