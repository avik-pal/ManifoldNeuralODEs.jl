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
    g;
    jacobian_ad=AutoForwardDiff(),
    manifold_jacobian=nothing,
    save=true,
    kwargs...,
)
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
            batched_matmul(BatchedOps.adjoint(J), BatchedOps.reshape(λ, :, 1)),
        ),
        t,
    )

    JJᵀ_fact = BatchedOps.cholesky!(batched_matmul(J, BatchedOps.adjoint(J)))

    internal_solve_failed = true
    fλ = f(λ)

    abstol = :abstol ∈ keys(proj.kwargs) ? proj.kwargs[:abstol] : default_abstol(eltype(u))
    maxiters = :maxiters ∈ keys(proj.kwargs) ? proj.kwargs[:maxiters] : 100

    for _ = 1:maxiters
        if maximum(abs, fλ) < abstol
            internal_solve_failed = false
            break
        end

        δλ = BatchedOps.ldiv!!(JJᵀ_fact, fλ)
        axpy!(-1, δλ, λ)

        fλ = f(λ)
    end

    internal_solve_failed && SciMLBase.terminate!(integrator, ReturnCode.ConvergenceFailure)

    u′ =
        u .+
        BatchedOps.vec(batched_matmul(BatchedOps.adjoint(J), BatchedOps.reshape(λ, :, 1)))
    copyto!(integrator.u, u′)
    return
end

@concrete struct ManifoldProjection <: AbstractManifoldProjectionAlgorithm
    g
    jacobian_ad
    manifold_jacobian
    kwargs
    single_factorize::Bool
end

function ManifoldProjection(
    g;
    jacobian_ad=AutoForwardDiff(),
    manifold_jacobian=nothing,
    save=true,
    single_factorize::Bool=true,
    kwargs...,
)
    affect! =
        ManifoldProjection(g, jacobian_ad, manifold_jacobian, kwargs, single_factorize)
    return DiscreteCallback(Returns(true), affect!; save_positions=(false, save))
end

function perform_affect!(integrator, proj::ManifoldProjection, u, p, t)
    if proj.single_factorize
        return perform_single_factorize_manifold_projection!(integrator, proj, u, p, t)
    else
        return perform_robust_manifold_projection!(integrator, proj, u, p, t)
    end
end

function perform_single_factorize_manifold_projection!(
    integrator,
    proj::ManifoldProjection,
    u::AbstractArray{T,N},
    _,
    t,
) where {T,N}
    J = if proj.manifold_jacobian === nothing
        batched_jacobian(Base.Fix2(proj.g, t), proj.jacobian_ad, u)
    else
        proj.manifold_jacobian(u, t)
    end

    if any(!isfinite, J)
        SciMLBase.terminate!(integrator, ReturnCode.Unstable)
        return
    end

    us = prod(size(u)[1:(N-1)])

    uJ = vcat(BatchedOps.vec(u), BatchedOps.vec(J))

    fetch_uJ = @closure uJ -> begin
        u′ = view(uJ, 1:us, :)
        J′ = reshape(view(uJ, (us+1):size(uJ, 1), :), size(J))
        return u′, J′
    end

    f = @closure (λ, uJ) -> begin
        u′, J′ = fetch_uJ(uJ)
        return proj.g(
            reshape(
                u′ .+ BatchedOps.vec(
                    batched_mul(
                        BatchedOps.adjoint(J′),
                        BatchedOps.reshape(λ, :, 1),
                    ),
                ),
                size(u),
            ),
            t,
        )
    end

    approx_jac = @closure (_, uJ) -> begin
        J′ = last(fetch_uJ(uJ))
        return batched_mul(J′, BatchedOps.adjoint(J′))
    end

    λ = ArrayInterface.aos_to_soa(zero(proj.g(u, t)))

    internal_prob = NonlinearProblem(NonlinearFunction{false}(f), λ, uJ)
    internal_alg = SingleFactorizeBatchedNewtonRaphson(approx_jac)
    sol = solve(internal_prob, internal_alg; proj.kwargs...)

    if sol isa SciMLBase.NonlinearSolution
        if !SciMLBase.successful_retcode(sol.retcode)
            SciMLBase.terminate!(integrator, sol.retcode)
        else
            uₛ =
                u .+ reshape(
                    BatchedOps.vec(
                        batched_matmul(
                            BatchedOps.adjoint(J),
                            BatchedOps.reshape(sol.u, :, 1),
                        ),
                    ),
                    size(u),
                )
            copyto!(integrator.u, uₛ)
        end
    elseif sol isa Tracker.TrackedArray
        uₛ =
            u .+ reshape(
                BatchedOps.vec(
                    batched_matmul(BatchedOps.adjoint(J), BatchedOps.reshape(sol, :, 1)),
                ),
                size(u),
            )
        integrator.u = uₛ
    else
        error("Support for $(typeof(sol)) not implemented yet...")
    end

    return
end

function perform_robust_manifold_projection!(
    integrator,
    proj::ManifoldProjection,
    u::AbstractArray{T,N},
    _,
    t,
) where {T,N}
    us = prod(size(u)[1:(N-1)])

    fetch_zλ = @closure zλ -> begin
        z′ = view(zλ, 1:us, :)
        λ′ = view(zλ, (us+1):size(zλ, 1), :)
        return z′, λ′
    end

    f = @closure (zλ, u) -> begin
        z′, λ′ = fetch_zλ(zλ)
        z′ = reshape(z′, size(u))

        # TODO: use `vector_jacobian_product` here
        J = if proj.manifold_jacobian === nothing
            batched_jacobian(Base.Fix2(proj.g, t), proj.jacobian_ad, z′)
        else
            proj.manifold_jacobian(z′, t)
        end

        Jᵀλ′ = BatchedOps.vec(
            batched_mul(BatchedOps.adjoint(J), BatchedOps.reshape(λ′, :, 1)),
        )
        z_resid = z′ .- u .- Jᵀλ′

        return vcat(z_resid, proj.g(z′, t))
    end

    λ = BatchedOps.vec(zero(proj.g(u, t)))

    internal_prob =
        NonlinearProblem(NonlinearFunction{false}(f), vcat(BatchedOps.vec(u), λ), u)
    sol = solve(internal_prob, BatchedNewtonRaphson(proj.jacobian_ad); proj.kwargs...)

    if sol isa SciMLBase.NonlinearSolution
        if !SciMLBase.successful_retcode(sol.retcode)
            SciMLBase.terminate!(integrator, sol.retcode)
        else
            uₛ = reshape(first(fetch_zλ(sol.u))[1:us, :], size(u))
            copyto!(integrator.u, uₛ)
        end
    elseif sol isa Tracker.TrackedArray
        uₛ = reshape(first(fetch_zλ(sol))[1:us, :], size(u))
        integrator.u = uₛ
    else  # Tracing based AD will come here
        error("Support for $(typeof(sol)) not implemented yet...")
    end

    return
end

# Base.getindex(A::SciMLBase.AbstractNoTimeSolution, I::Vararg{Int, N}) where {N} = A.u[I...]
