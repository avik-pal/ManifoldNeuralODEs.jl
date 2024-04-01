# TODO: We should remove the entire passing `p` to the manifold part?
# If we know that
abstract type AbstractManifoldProjectionAlgorithm{noparamgrad} end

@inline _no_param_gradient(::AbstractManifoldProjectionAlgorithm{PG}) where {PG} = PG
@inline _no_param_gradient(::Type{<:AbstractManifoldProjectionAlgorithm{PG}}) where {PG} = PG

function (alg::AbstractManifoldProjectionAlgorithm{NPG})(integrator) where {NPG}
    (; u, p, t) = integrator
    return perform_affect!(integrator, alg, u, p, t)
end

# Simple Manifold Projection: Doesn't construct a NonlinearProblem so we AD through it if
# needed. Also useful for generating data
@concrete struct SimpleManifoldProjection{noparamgrad} <:
                 AbstractManifoldProjectionAlgorithm{noparamgrad}
    g
    jacobian_ad
    manifold_jacobian
    kwargs
end

function perform_affect!(integrator, proj::SimpleManifoldProjection, u, p, t)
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

    # Path to allow testing
    integrator === nothing && return u .+ λ * J

    internal_solve_failed && SciMLBase.terminate!(integrator, ReturnCode.ConvergenceFailure)

    u′ = u .+ λ * J
    copyto!(integrator.u, u′)
end

function SimpleManifoldProjection{PG}(g; jacobian_ad=AutoForwardDiff(),
        manifold_jacobian=nothing, save=true, kwargs...) where {PG}
    affect! = SimpleManifoldProjection{PG}(g, jacobian_ad, manifold_jacobian, kwargs)
    condition = (u, t, integrator) -> true
    return DiscreteCallback(condition, affect!; save_positions=(false, save))
end

function SimpleManifoldProjection(
        g; no_param_gradient::Val{PG}=Val(true), kwargs...) where {PG}
    return SimpleManifoldProjection{PG}(g; kwargs...)
end

# Single Factorize Jacobian Projector
@concrete struct SingleFactorizeManifoldProjection{noparamgrad} <:
                 AbstractManifoldProjectionAlgorithm{noparamgrad}
    g
    jacobian_ad
    manifold_jacobian
    kwargs
end

@concrete struct SingleFactorizeNewtonRaphson <: AbstractSimpleNonlinearSolveAlgorithm
    jacobian_ad
end

function perform_affect!(integrator, alg::SingleFactorizeManifoldProjection, u, p, t)
    # ReverseDiff is un-reliable with array structure propagation
    p_ax = ComponentArrays.getaxes(p)
    p_data = ComponentArrays.getdata(p)
    u_size, u_len, p_len = size(u), length(u), length(p)

    J = if alg.manifold_jacobian === nothing
        batched_jacobian(alg.jacobian_ad, @closure((u, p)->alg.g(u, p, t)), u, p)
    else
        _wrap_batched_array(alg.manifold_jacobian(u, p, t))
    end
    J_len = length(J.data)

    fetch_upJ = @closure upJ -> begin
        u_ = reshape(@view(upJ[1:u_len]), u_size)
        p_ = ComponentArray(@view(upJ[(u_len + 1):(u_len + p_len)]), p_ax)
        J_ = UniformBlockDiagonalOperator(reshape(
            @view(upJ[(u_len + p_len + 1):(u_len + p_len + J_len)]), size(J.data)))
        return u_, p_, J_
    end

    f = @closure (λ, upJ) -> begin
        u_, p_, J_ = fetch_upJ(upJ) 
        λ_ = reshape(λ, :, nbatches(J_))  # FIXME: Thanks ReverseDiff
        X = alg.g(u_ .+ λ_ * J_, p_, t)
        return X
    end

    jac = @closure (λ, upJ) -> begin
        _, _, J_ = fetch_upJ(upJ)
        return J_ * J_'
    end

    upJ = vcat(vec(u), p_data, vec(J.data))

    @show typeof(upJ)

    λ = CRC.@ignore_derivatives begin
        fill!(alg.g(u, p, t), false)
    end
    internal_prob = NonlinearProblem(NonlinearFunction{false}(f; jac), λ, upJ)
    internal_alg = SingleFactorizeNewtonRaphson(alg.jacobian_ad)
    sol = solve(internal_prob, internal_alg; alg.kwargs...)

    # Path to allow testing
    integrator === nothing && return u .+ sol.u * J

    if !(sol isa SciMLBase.NonlinearSolution) # ReverseDiff so we know CPU
        u_arr = Array(sol)
        copyto!(integrator.u, u .+ u_arr * J)
        return
    end
    if !SciMLBase.successful_retcode(sol.retcode)
        SciMLBase.terminate!(integrator, sol.retcode)
        return
    end
    copyto!(integrator.u, u .+ sol.u * J)
    return
end

# This allows us to enjoy all the benefits of adjoints defined upstream
function SciMLBase.__solve(prob::NonlinearProblem, alg::SingleFactorizeNewtonRaphson,
        args...; abstol=nothing, maxiters=1000, kwargs...)
    λ = copy(prob.u0)
    T = eltype(λ)

    @show T

    # Initial λ is assumed to be zero
    J = if prob.f.jac === nothing
        batched_jacobian(alg.jacobian_ad, prob.f, λ, prob.p)
    else
        _wrap_batched_array(prob.f.jac(λ, prob.p))
    end

    JJᵀ_fact = cholesky!(J * J')

    abstol = abstol === nothing ? real(oneunit(T)) * (eps(real(one(T))))^(4 // 5) : abstol

    internal_solve_failed = true
    fλ = prob.f(λ, prob.p)
    for _ in 1:maxiters
        if maximum(abs, fλ) < abstol
            internal_solve_failed = false
            break
        end

        ldiv!(JJᵀ_fact, fλ)
        axpy!(-1, fλ, λ)

        fλ = prob.f(λ, prob.p)
    end

    if internal_solve_failed
        return SciMLBase.build_solution(
            prob, alg, λ, fλ; retcode=ReturnCode.ConvergenceFailure)
    end
    return SciMLBase.build_solution(prob, alg, λ, fλ; retcode=ReturnCode.Success)
end

function SingleFactorizeManifoldProjection{PG}(g; jacobian_ad=AutoForwardDiff(),
        manifold_jacobian=nothing, save=true, kwargs...) where {PG}
    affect! = SingleFactorizeManifoldProjection{PG}(
        g, jacobian_ad, manifold_jacobian, kwargs)
    condition = (u, t, integrator) -> true
    return DiscreteCallback(condition, affect!; save_positions=(false, save))
end

function SingleFactorizeManifoldProjection(
        g; no_param_gradient::Val{PG}=Val(true), kwargs...) where {PG}
    return SingleFactorizeManifoldProjection{PG}(g; kwargs...)
end
