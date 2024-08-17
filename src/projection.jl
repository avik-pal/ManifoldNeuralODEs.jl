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

function perform_affect!(integrator, proj::SimpleManifoldProjection, u, p, t)
    λ = proj.g(u, t)
    fill!(λ, false)
    T = eltype(λ)

    J = if proj.manifold_jacobian === nothing
        gᵤ = StatefulLuxLayer{true}(ManifoldLayer(proj.g), nothing, (; t))
        BatchedOps.jacobian(gᵤ, proj.jacobian_ad, u)
    else
        proj.manifold_jacobian(u, t)
    end

    JJᵀ_fact = BatchedOps.cholesky!(BatchedOps.matmul(J, BatchedOps.adjoint(J)))

    f = @closure (λ, p) -> proj.g(
        u .+ BatchedOps.vec(BatchedOps.matmul(
            BatchedOps.adjoint(J), BatchedOps.reshape(λ, :, 1))),
        t)

    abstol = haskey(proj.kwargs, :abstol) ? proj.kwargs[:abstol] : default_abstol(T)

    internal_solve_failed = false
    for _ in 1:(haskey(proj.kwargs, :maxiters) ? proj.kwargs[:maxiters] : 100)
        fλ = f(λ, p)

        if maximum(abs, fλ) < abstol
            internal_solve_failed = false
            break
        end

        ldiv!(JJᵀ_fact, fλ)
        axpy!(-1, fλ, λ)
    end

    internal_solve_failed && SciMLBase.terminate!(integrator, ReturnCode.ConvergenceFailure)

    u′ = u .+ BatchedOps.vec(BatchedOps.matmul(
        BatchedOps.adjoint(J), BatchedOps.reshape(λ, :, 1)))
    copyto!(integrator.u, u′)
    return
end
