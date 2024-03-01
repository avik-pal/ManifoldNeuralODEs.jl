# Manifold Projection using Callbacks
## I have a custom version of BatchedManifoldProjection Operator here for ease of experimentation
@concrete mutable struct FixedTimeDynamics
    f
    t::Any
end

(f::FixedTimeDynamics{F})(u, p) where {F} = f.f(u, p, f.t)

isinplace(::FixedTimeDynamics) = false

@concrete mutable struct BatchedManifoldProjection{nlls, nocache}
    g
    manifold_jacobian
    ft_jac
    jacobian_ad
    nlcache::Any
    nlsolve
    kwargs
end

# Now make `affect!` for this:
function (p::BatchedManifoldProjection{nlls, nocache})(integrator) where {nlls, nocache}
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

__copy_to_integrator!(integrator, sol::AbstractArray) = copyto!(integrator.u, sol)
__copy_to_integrator!(integrator, sol) = copyto!(integrator.u, sol.u)

@inline function __manifold_initialize(cb, u, t, integrator)
    return __manifold_initialize(cb.affect!, u, t, integrator)
end

function __manifold_initialize(affect!::BatchedManifoldProjection{nlls, nocache},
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
        affect!.nlcache = init(nlprob, affect!.nlsolve; maxiters=10, affect!.kwargs...)
    end
    u_modified!(integrator, false)
end

function BatchedManifoldProjection(g; jacobian_ad=AutoForwardDiff(), nlsolve=missing,
        save=true, manifold_jacobian=nothing, nlls=Val(true),
        nocache=Val(true), projection_threshold=nothing, kwargs...)
    # `nothing` is a valid solver, so this need to be `missing`
    _nlls = _unwrap_val(nlls)
    _nocache = _unwrap_val(nocache)
    _nlsolve = nlsolve === missing ? (_nlls ? SimpleGaussNewton() : SimpleNewtonRaphson()) :
               nlsolve
    affect! = BatchedManifoldProjection{_nlls, _nocache}(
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
