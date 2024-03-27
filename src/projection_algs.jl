# If we know that
abstract type AbstractManifoldProjectionAlgorithm{noparamgrad} end

@inline _no_param_gradient(::AbstractManifoldProjectionAlgorithm{PG}) where {PG} = PG

# Single Factorize Jacobian Projector
@concrete struct SingleFactorizeManifoldProjection{noparamgrad} <:
                 AbstractManifoldProjectionAlgorithm{noparamgrad}
    g
    jacobian_ad
    manifold_jacobian
    kwargs
end

function (proj::SingleFactorizeManifoldProjection)(integrator)
    (; u, p, t) = integrator

    g = @closure (u, p) -> proj.g(u, p, t)

    λ = g(u, p)
    fill!(λ, false)
    T = eltype(λ)

    J = if proj.manifold_jacobian === nothing
        batched_jacobian(proj.jacobian_ad, g, u, p)
    else
        _wrap_batched_array(proj.manifold_jacobian(u, p, t))
    end

    JJᵀ_fact = cholesky!(J * J')

    f = @closure (λ, p) -> g(u .+ λ * J, p)

    abstol = haskey(proj.kwargs, :abstol) ? proj.kwargs[:abstol] :
             real(oneunit(T)) * (eps(real(one(T))))^(4 // 5)

    internal_solve_failed = true
    for i in 1:(haskey(proj.kwargs, :maxiters) ? proj.kwargs[:maxiters] : 1000)
        fλ = f(λ, p)

        if maximum(abs, fλ) < abstol
            internal_solve_failed = false
            break
        end

        ldiv!(JJᵀ_fact, fλ)
        axpy!(-1, fλ, λ)
    end

    internal_solve_failed && SciMLBase.terminate!(integrator, ReturnCode.ConvergenceFailure)

    LinearAlgebra.mul!(u, λ, J, true, true)
    copyto!(integrator.u, u)
end

function SingleFactorizeManifoldProjection(
        g; jacobian_ad=AutoForwardDiff(), manifold_jacobian=nothing,
        no_param_gradient::Val{PG}=Val(true), save=true, kwargs...) where {PG}
    affect! = SingleFactorizeManifoldProjection{PG}(
        g, jacobian_ad, manifold_jacobian, kwargs)
    condition = (u, t, integrator) -> true
    return DiscreteCallback(condition, affect!; save_positions=(false, save))
end
