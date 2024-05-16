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

function SimpleManifoldProjection(g::G; jacobian_ad=AutoForwardDiff(),
        manifold_jacobian=nothing, save=true, kwargs...) where {G}
    affect! = SimpleManifoldProjection(g, jacobian_ad, manifold_jacobian, kwargs)
    return DiscreteCallback(Returns(true), affect!; save_positions=(false, save))
end

# This implementation is needed to verify correctness of the internal adjoint for the
# nonlinear solve
function perform_affect!(integrator, proj::SimpleManifoldProjection, u, p, t)
    λ = __construct_lambda(proj.g(u, t))
    T = eltype(λ)

    J = if proj.manifold_jacobian === nothing
        gₚ = StatefulLuxLayer{true}(
            Lux.WrappedFunction(Base.Fix2(proj.g, t)), NamedTuple(), NamedTuple())
        Lux.batched_jacobian(gₚ, proj.jacobian_ad, u)
    else
        proj.manifold_jacobian(u, t)
    end

    JJᵀ_fact = batched_cholesky!!(J ⊠ permutedims(J, (2, 1, 3)))

    f = @closure (λ, p) -> proj.g(
        u .+ dropdims(permutedims(J, (2, 1, 3)) ⊠ reshape(λ, 1, size(λ)...); dims=2), t)

    abstol = haskey(proj.kwargs, :abstol) ? proj.kwargs[:abstol] :
             real(oneunit(T)) * (eps(real(one(T))))^(4 // 5)

    internal_solve_failed = true
    for i in 1:(haskey(proj.kwargs, :maxiters) ? proj.kwargs[:maxiters] : 1000)
        fλ = f(λ, p)

        if maximum(abs, fλ) < abstol
            internal_solve_failed = false
            break
        end

        fλ = batched_ldiv!!(JJᵀ_fact, fλ)
        if ArrayInterface.can_setindex(λ)
            λ .-= fλ
        else
            λ = λ .- fλ
        end
    end

    internal_solve_failed && SciMLBase.terminate!(integrator, ReturnCode.ConvergenceFailure)

    u′ = u .+ dropdims(permutedims(J, (2, 1, 3)) ⊠ reshape(λ, 1, size(λ)...); dims=2)
    SciMLBase.set_u!(integrator, u′)
end

# Single Factorize Jacobian Projector
@concrete struct SingleFactorizeManifoldProjection <: AbstractManifoldProjectionAlgorithm
    g
    jacobian_ad
    manifold_jacobian
    kwargs
end

function SingleFactorizeManifoldProjection(g::G; jacobian_ad=AutoForwardDiff(),
        manifold_jacobian=nothing, save=true, kwargs...) where {G}
    affect! = SingleFactorizeManifoldProjection(g, jacobian_ad, manifold_jacobian, kwargs)
    return DiscreteCallback(Returns(true), affect!; save_positions=(false, save))
end

@concrete struct SingleFactorizeNewtonRaphson <: AbstractBatchedNonlinearAlgorithm
    jacobian_ad
    approx_jac
end

function perform_affect!(integrator, alg::SingleFactorizeManifoldProjection, u, p, t)
    u_size, u_len = size(u), length(u)

    if alg.manifold_jacobian === nothing  # use AD to compute this Jacobian
        gᵤ_model = StatefulLuxLayer{true}(
            Lux.WrappedFunction(Base.Fix2(alg.g, t)), NamedTuple(), NamedTuple())
        J = Lux.batched_jacobian(gᵤ_model, alg.jacobian_ad, u)
    else
        J = alg.manifold_jacobian(u, t)
    end
    J_len = length(J)

    fetch_uJ = @closure uJ -> begin
        u_ = reshape(@view(uJ[1:u_len]), u_size)
        J_ = reshape(@view(uJ[(u_len + 1):(u_len + J_len)]), size(J))
        return u_, J_
    end

    f = @closure (λ, uJ) -> begin
        u_, J_ = fetch_uJ(uJ)
        u__ = u_ .+ dropdims(permutedims(J_, (2, 1, 3)) ⊠ reshape(λ, 1, size(λ)...); dims=2)
        return alg.g(u__, t)
    end

    approx_jac = @closure (λ, uJ) -> last(fetch_uJ(uJ))

    uJ = vcat(vec(u), vec(J))
    λ = __construct_lambda(alg.g(u, t))
    # Don't pass in `jac`, it will mess up the adjoint calculation
    internal_prob = NonlinearProblem(NonlinearFunction{false}(f), λ, uJ)
    internal_alg = SingleFactorizeNewtonRaphson(alg.jacobian_ad, approx_jac)
    sol = solve(internal_prob, internal_alg; alg.kwargs...)

    if !(sol isa SciMLBase.NonlinearSolution)
        if sol isa Tracker.TrackedArray || eltype(sol) <: Tracker.TrackedReal
            u′ = u .+
                 dropdims(permutedims(J, (2, 1, 3)) ⊠ reshape(sol, 1, size(λ)...); dims=2)
            SciMLBase.set_u!(integrator, u′)
        else # ReverseDiff so we know CPU
            u′ = u .+ dropdims(
                permutedims(J, (2, 1, 3)) ⊠ reshape(Array(sol), 1, size(λ)...); dims=2)
            copyto!(integrator.u, u′)
        end
        return
    end
    if !SciMLBase.successful_retcode(sol.retcode)
        SciMLBase.terminate!(integrator, ReturnCode.ConvergenceFailure)
        return
    end

    u′ = u .+ dropdims(permutedims(J, (2, 1, 3)) ⊠ reshape(λ, 1, size(λ)...); dims=2)
    SciMLBase.set_u!(integrator, u′)
    return
end

@inline function __construct_lambda(λ::AbstractArray)
    return CRC.@ignore_derivatives begin
        ArrayInterface.aos_to_soa(fill!(λ, false))
    end
end
@inline function __construct_lambda(λ::Tracker.TrackedArray)
    λ = Tracker.data(λ)
    fill!(λ, false)
    return Tracker.param(λ)
end

# This allows us to enjoy all the benefits of adjoints defined upstream
function SciMLBase.__solve(prob::NonlinearProblem, alg::SingleFactorizeNewtonRaphson,
        args...; abstol=nothing, maxiters=1000, kwargs...)
    λ = copy(prob.u0)
    T = eltype(λ)

    # Initial λ is assumed to be zero
    J = alg.approx_jac(λ, prob.p)
    JJᵀ_fact = batched_cholesky!!(J ⊠ permutedims(J, (2, 1, 3)))

    abstol = abstol === nothing ? real(oneunit(T)) * (eps(real(one(T))))^(4 // 5) : abstol

    internal_solve_failed = true
    fλ = prob.f(λ, prob.p)
    for i in 1:maxiters
        if maximum(abs, fλ) < abstol
            internal_solve_failed = false
            break
        end

        fλ = batched_ldiv!!(JJᵀ_fact, fλ)
        if ArrayInterface.can_setindex(λ)
            λ .-= fλ
        else
            λ = λ .- fλ
        end

        fλ = prob.f(λ, prob.p)
    end

    if internal_solve_failed
        return SciMLBase.build_solution(
            prob, alg, λ, fλ; retcode=ReturnCode.ConvergenceFailure)
    end
    return SciMLBase.build_solution(prob, alg, λ, fλ; retcode=ReturnCode.Success)
end

# More Robust but expensive projection
# @concrete struct RobustManifoldProjection <: AbstractManifoldProjectionAlgorithm
#     g
#     manifold_jacobian
#     nlsolve_alg
#     kwargs
# end

# function RobustManifoldProjection(
#         g::G; manifold_jacobian=nothing, save=true, jacobian_ad=nothing,
#         nlsolve_alg=BatchedRoutines.BatchedSimpleNewtonRaphson(), kwargs...) where {G}
#     if jacobian_ad !== nothing
#         @warn "RobustManifoldProjection ignores `jacobian_ad`. Pass `nlsove_alg` instead." maxlog=1
#     end
#     affect! = RobustManifoldProjection{PG}(g, manifold_jacobian, nlsolve_alg, kwargs)
#     return DiscreteCallback(Returns(true), affect!; save_positions=(false, save))
# end

# function perform_affect!(integrator, alg::RobustManifoldProjection, u, p, t)
#     u_size = size(u)

#     @assert ndims(u) == 2
#     @assert alg.manifold_jacobian!==nothing "Not implemented other case"

#     fetch_zλ = @closure zλ -> begin
#         z_ = reshape(@view(zλ[1:u_size[1], :]), u_size)
#         λ_ = reshape(@view(zλ[(u_size[1] + 1):end, :]), :, u_size[2])
#         return z_, λ_
#     end

#     f = @closure (zλ, u) -> begin
#         u_ = reshape(u, u_size)
#         z_, λ_ = fetch_zλ(zλ)

#         # TODO: use VJP here
#         J = _wrap_batched_array(alg.manifold_jacobian(z_, t))
#         z_resid = z_ .- u_ .- J' * λ
#         g_resid = alg.g(z_, t)
#         resid = vcat(z_resid, g_resid)

#         return resid
#     end

#     λ = CRC.@ignore_derivatives begin
#         fill!(alg.g(u, t), false)
#     end
#     # TODO: batched problems
#     internal_prob = NonlinearProblem(NonlinearFunction{false}(f), vcat(u, λ), u)
#     sol = solve(internal_prob, alg.nlsolve_alg; alg.kwargs...)

#     # Path to allow testing
#     integrator === nothing && return first(fetch_zλ(sol.u))

#     if !(sol isa SciMLBase.NonlinearSolution) # ReverseDiff so we know CPU
#         z = first(fetch_zλ(sol))
#         copyto!(integrator.u, z)
#         return
#     end
#     if !SciMLBase.successful_retcode(sol.retcode)
#         SciMLBase.terminate!(integrator, ReturnCode.ConvergenceFailure)
#         return
#     end
#     copyto!(integrator.u, first(fetch_zλ(sol.u)))
#     return
# end
