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
    g = @closure (u, p) -> proj.g(u, t)

    λ = g(u, p)
    fill!(λ, false)
    T = eltype(λ)

    J = if proj.manifold_jacobian === nothing
        batched_jacobian(proj.jacobian_ad, g, u, p)
    else
        _wrap_batched_array(proj.manifold_jacobian(u, t))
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

@concrete struct SingleFactorizeNewtonRaphson <:
                 BatchedRoutines.AbstractBatchedNonlinearAlgorithm
    jacobian_ad
    approx_jac
end

function perform_affect!(integrator, alg::SingleFactorizeManifoldProjection, u, p, t)
    u_size, u_len = size(u), length(u)

    J = if alg.manifold_jacobian === nothing
        batched_jacobian(alg.jacobian_ad, @closure(u->alg.g(u, t)), u)
    else
        _wrap_batched_array(alg.manifold_jacobian(u, t))
    end
    J_len = length(J.data)

    fetch_uJ = @closure uJ -> begin
        u_ = reshape(@view(uJ[1:u_len]), u_size)
        J_ = UniformBlockDiagonalOperator(reshape(
            @view(uJ[(u_len + 1):(u_len + J_len)]), size(J.data)))
        return u_, J_
    end

    f = @closure (λ, uJ) -> begin
        u_, J_ = fetch_uJ(uJ)
        λ_ = reshape(λ, :, nbatches(J_))  # FIXME: Thanks ReverseDiff
        X = alg.g(u_ .+ λ_ * J_, t)
        return X
    end

    approx_jac = @closure (λ, uJ) -> last(fetch_uJ(uJ))

    uJ = vcat(vec(u), vec(J.data))

    λ = CRC.@ignore_derivatives begin
        fill!(alg.g(u, t), false)
    end
    # Don't pass in `jac`, it will mess up the adjoint calculation
    internal_prob = NonlinearProblem(NonlinearFunction{false}(f), λ, uJ)
    internal_alg = SingleFactorizeNewtonRaphson(alg.jacobian_ad, approx_jac)
    sol = solve(internal_prob, internal_alg; alg.kwargs...)

    # Path to allow testing
    integrator === nothing && return u .+ sol.u * J

    if !(sol isa SciMLBase.NonlinearSolution) # ReverseDiff so we know CPU
        u_arr = Array(sol)
        copyto!(integrator.u, u .+ u_arr * J)
        return
    end
    if !SciMLBase.successful_retcode(sol.retcode)
        SciMLBase.terminate!(integrator, ReturnCode.ConvergenceFailure)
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

    # Initial λ is assumed to be zero
    J = alg.approx_jac(λ, prob.p)
    JJᵀ_fact = cholesky!(J * J')

    abstol = abstol === nothing ? real(oneunit(T)) * (eps(real(one(T))))^(4 // 5) : abstol

    internal_solve_failed = true
    fλ = prob.f(λ, prob.p)
    for i in 1:maxiters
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

# More Robust but expensive projection
@concrete struct RobustManifoldProjection{noparamgrad} <:
                 AbstractManifoldProjectionAlgorithm{noparamgrad}
    g
    manifold_jacobian
    nlsolve_alg
    kwargs
end

function RobustManifoldProjection{PG}(
        g; manifold_jacobian=nothing, save=true, jacobian_ad=nothing,
        nlsolve_alg=BatchedRoutines.BatchedSimpleNewtonRaphson(), kwargs...) where {PG}
    if jacobian_ad !== nothing
        @warn "RobustManifoldProjection ignores `jacobian_ad`. Pass `nlsove_alg` instead." maxlog=1
    end
    affect! = RobustManifoldProjection{PG}(g, manifold_jacobian, nlsolve_alg, kwargs)
    condition = (u, t, integrator) -> true
    return DiscreteCallback(condition, affect!; save_positions=(false, save))
end

function RobustManifoldProjection(
        g; no_param_gradient::Val{PG}=Val(true), kwargs...) where {PG}
    return RobustManifoldProjection{PG}(g; kwargs...)
end

function perform_affect!(integrator, alg::RobustManifoldProjection, u, p, t)
    u_size = size(u)

    @assert ndims(u) == 2
    @assert alg.manifold_jacobian!==nothing "Not implemented other case"

    fetch_zλ = @closure zλ -> begin
        z_ = reshape(@view(zλ[1:u_size[1], :]), u_size)
        λ_ = reshape(@view(zλ[(u_size[1] + 1):end, :]), :, u_size[2])
        return z_, λ_
    end

    f = @closure (zλ, u) -> begin
        u_ = reshape(u, u_size)
        z_, λ_ = fetch_zλ(zλ)

        # TODO: use VJP here
        J = _wrap_batched_array(alg.manifold_jacobian(z_, t))
        z_resid = z_ .- u_ .- λ_ * J
        g_resid = alg.g(z_, t)
        resid = vcat(z_resid, g_resid)

        return resid
    end

    λ = CRC.@ignore_derivatives begin
        fill!(alg.g(u, t), false)
    end
    # TODO: batched problems
    internal_prob = NonlinearProblem(NonlinearFunction{false}(f), vcat(u, λ), u)
    sol = solve(internal_prob, alg.nlsolve_alg; alg.kwargs...)

    # Path to allow testing
    integrator === nothing && return first(fetch_zλ(sol.u))

    if !(sol isa SciMLBase.NonlinearSolution) # ReverseDiff so we know CPU
        z = first(fetch_zλ(sol))
        copyto!(integrator.u, z)
        return
    end
    if !SciMLBase.successful_retcode(sol.retcode)
        SciMLBase.terminate!(integrator, ReturnCode.ConvergenceFailure)
        return
    end
    copyto!(integrator.u, first(fetch_zλ(sol.u)))
    return
end
