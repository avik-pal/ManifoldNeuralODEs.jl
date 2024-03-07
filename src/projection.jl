# Manifold Projection using Callbacks
## I have a custom version of BatchedManifoldProjection Operator here for ease of experimentation
@concrete mutable struct FixedTimeDynamics
    f
    t::Any
end

(f::FixedTimeDynamics{F})(u, p) where {F} = f.f(u, p, f.t)

isinplace(::FixedTimeDynamics) = false

@concrete mutable struct BatchedManifoldProjection{nlls, nocache, lm}  # lm --> lagrange multiplier
    g
    manifold_jacobian
    ft_jac
    jacobian_ad
    nlcache::Any
    nlsolve
    kwargs
end

# Now make `affect!` for this:
function (p::BatchedManifoldProjection{nlls, nocache, false})(integrator) where {
        nlls, nocache}
    # update current time if residual function is time-dependent
    p.g.t = integrator.t
    p.manifold_jacobian === nothing || (p.ft_jac.t = integrator.t)

    if nocache
        nlprob = if nlls
            NonlinearLeastSquaresProblem(p.g, integrator.u, integrator.p)
        else
            NonlinearProblem(p.g, integrator.u, integrator.p)
        end
        sol = solve(nlprob, p.nlsolve; maxiters=10, p.kwargs...)
    else
        # solve the nonlinear problem
        reinit!(p.nlcache, integrator.u; p=integrator.p)
        sol = solve!(p.nlcache)
    end

    # If sol is a reversediff trackedarray let it pass through
    if hasmethod(successful_retcode, Tuple{typeof(sol)}) && !successful_retcode(sol)
        terminate!(integrator, sol.retcode)
        return
    end

    __copy_to_integrator!(integrator, sol)
end

function (p::BatchedManifoldProjection{nlls, true, true})(integrator) where {nlls}
    # update current time if residual function is time-dependent
    p.g.t = integrator.t
    if p.manifold_jacobian === nothing
        prob = NonlinearProblem(NonlinearFunction{false}(p.g), integrator.u, integrator.p)
    else
        p.ft_jac.t = integrator.t
        jac = @closure (u, p__) -> begin
            J = p.ft_jac(u, p__)
            return BlockDiagonal(_eachslice(J, Val(3)))
        end
        prob = NonlinearProblem(
            NonlinearFunction{false}(p.g; jac), integrator.u, integrator.p)
    end

    sol = solve(prob, p.nlsolve; p.kwargs...)

    # # If sol is a reversediff trackedarray let it pass through
    # if hasmethod(successful_retcode, Tuple{typeof(sol)}) && !successful_retcode(sol)
    #     terminate!(integrator, sol.retcode)
    #     return
    # end

    __copy_to_integrator!(integrator, sol)
end

__copy_to_integrator!(integrator, sol::AbstractArray) = copyto!(integrator.u, sol)
__copy_to_integrator!(integrator, sol) = copyto!(integrator.u, sol.u)

@inline function __manifold_initialize(cb, u, t, integrator)
    return __manifold_initialize(cb.affect!, u, t, integrator)
end

function __manifold_initialize(affect!::BatchedManifoldProjection{nlls, nocache, false},
        u, t, integrator) where {nlls, nocache}
    if affect!.manifold_jacobian === nothing
        jac = @closure (u, p) -> begin
            J = batched_jacobian(affect!.jacobian_ad, affect!.g, u, p)
            return BlockDiagonal(_eachslice(J, Val(3)))
        end
    else
        jac = @closure (u, p) -> begin
            J = affect!.ft_jac(u, p)
            return BlockDiagonal(_eachslice(J, Val(3)))
        end
    end

    nlfunc = NonlinearFunction{false}(affect!.g; jac)

    if nocache
        affect!.nlcache = nlfunc
    else
        nlprob = if nlls
            NonlinearLeastSquaresProblem(nlfunc, u, integrator.p)
        else
            NonlinearProblem(nlfunc, u, integrator.p)
        end
        affect!.nlcache = init(nlprob, affect!.nlsolve; affect!.kwargs...)
    end
    u_modified!(integrator, false)
end

# Lagrange Multipliers to solve the Constrained Optimization Problem
function __manifold_initialize(
        affect!::BatchedManifoldProjection{nlls, true, true}, u, t, integrator) where {nlls}
    u_modified!(integrator, false)
end

function BatchedManifoldProjection(
        g; jacobian_ad=AutoForwardDiff(), nlsolve=missing, save=true,
        manifold_jacobian=nothing, nlls=Val(true), nocache=Val(true),
        projection_threshold=nothing, lagrange_multiplier=Val(true), kwargs...)
    # `nothing` is a valid solver, so this need to be `missing`
    _nlls, _nocache, _lagrange_multiplier = (
        _unwrap_val(nlls), _unwrap_val(nocache), _unwrap_val(lagrange_multiplier))
    _nlsolve = ifelse(nlsolve === missing,
        ifelse(_lagrange_multiplier, SimpleNewtonRaphsonProjector(),
            ifelse(_nlls, SimpleGaussNewton(), SimpleNewtonRaphson())),
        nlsolve)
    if _lagrange_multiplier
        @assert _nlsolve isa SimpleNewtonRaphsonProjector
        @assert _nocache "Lagrange Multiplier doesn't support caching yet."
    end
    affect! = BatchedManifoldProjection{_nlls, _nocache, _lagrange_multiplier}(
        FixedTimeDynamics(g, 0), manifold_jacobian,
        FixedTimeDynamics(manifold_jacobian, 0), jacobian_ad, nothing, _nlsolve, kwargs)
    if projection_threshold !== nothing
        condition = (u, t, integrator) -> maximum(abs, g(u, integrator.p, t)) >
                                          projection_threshold
    else
        condition = (u, t, integrator) -> true
    end
    return DiscreteCallback(
        condition, affect!; initialize=__manifold_initialize, save_positions=(false, save))
end

@concrete struct ManifoldProjectedNeuralODE{G} <: AbstractManifoldNeuralODE
    model
    g::G
    tspan
    jacobian_ad
    manifold_jacobian
    args
    callback_kwargs
    kwargs
end

function ManifoldProjectedNeuralODE(
        model, g::G, tspan, args...; jacobian_ad=AutoForwardDiff(),
        manifold_jacobian=nothing, callback_kwargs=(;), kwargs...) where {G}
    return ManifoldProjectedNeuralODE(
        model, g, tspan, jacobian_ad, manifold_jacobian, args, callback_kwargs, kwargs)
end

function (node::ManifoldProjectedNeuralODE{G})(x, ps, st) where {G}
    model = StatefulLuxLayer(node.model, nothing, st)

    dudt(u, p, t) = model(u, p)

    ff = ODEFunction{false}(dudt)
    callback = BatchedManifoldProjection(node.g; node.jacobian_ad, node.manifold_jacobian,
        save=false, node.callback_kwargs...)

    haskey(node.kwargs, :callback) &&
        (callback = CallbackSet(callback, node.kwargs[:callback]))

    prob = ODEProblem(ff, x, node.tspan, ps)

    return (solve(prob, node.args...; node.kwargs..., callback), model.st)
end
