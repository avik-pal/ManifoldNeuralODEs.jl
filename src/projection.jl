# Manifold Projection using Callbacks
## I have a custom version of BatchedManifoldProjection Operator here for ease of experimentation
@concrete mutable struct FixedTimeDynamics
    f
    t
end

(f::FixedTimeDynamics{F})(u, p) where {F} = f.f(u, p, f.t)

isinplace(::FixedTimeDynamics) = false

@concrete mutable struct BatchedManifoldProjection{nlls}
    g
    jacobian_ad
    nlcache::Any
    nlsolve
    kwargs
end

# Now make `affect!` for this:
function (p::BatchedManifoldProjection)(integrator)
    # update current time if residual function is time-dependent
    p.g.t = integrator.t

    # solve the nonlinear problem
    reinit!(p.nlcache, integrator.u; p=integrator.p)
    sol = solve!(p.nlcache)

    if !successful_retcode(sol)
        terminate!(integrator, sol.retcode)
        return
    end

    copyto!(integrator.u, sol.u)
end

@inline function __manifold_initialize(cb, u, t, integrator)
    return __manifold_initialize(cb.affect!, u, t, integrator)
end

function __manifold_initialize(
        affect!::BatchedManifoldProjection{nlls}, u, t, integrator) where {nlls}
    jac = @closure (u, p) -> begin
        J = batched_jacobian(affect!.jacobian_ad, Base.Fix2(affect!.g, p), u)
        return BlockDiagonal(_eachslice(J, Val(3)))
    end

    nlfunc = NonlinearFunction{false}(affect!.g; jac)
    nlprob = if nlls
        NonlinearLeastSquaresProblem(nlfunc, u, integrator.p)
    else
        NonlinearProblem(nlfunc, u, integrator.p)
    end
    affect!.nlcache = init(
        nlprob, affect!.nlsolve; termination_condition=AbsNormTerminationMode(),
        maxiters=10, affect!.kwargs...)
    u_modified!(integrator, false)
end

function BatchedManifoldProjection(
        g; jacobian_ad=AutoForwardDiff(), nlsolve=missing, save=true,
        nlls=Val(true), tType::Type{TT}=Float32, kwargs...) where {TT}
    # `nothing` is a valid solver, so this need to be `missing`
    _nlls = _unwrap_val(nlls)
    _nlsolve = nlsolve === missing ? (_nlls ? SimpleGaussNewton() : SimpleNewtonRaphson()) :
               nlsolve
    affect! = BatchedManifoldProjection{_nlls}(
        FixedTimeDynamics(g, TT(0.0)), jacobian_ad, nothing, _nlsolve, kwargs)
    condition = (u, t, integrator) -> true
    return DiscreteCallback(
        condition, affect!; initialize=__manifold_initialize, save_positions=(false, save))
end
