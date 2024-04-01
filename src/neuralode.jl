function _update_tspan_saveat(model, tspan, saveat)
    model = @set model.tspan = tspan
    return @set model.kwargs = merge(NamedTuple(model.kwargs), (; saveat=saveat))
end

# Vanilla Neural ODE
@concrete struct NeuralODE <: AbstractNeuralODE
    model
    tspan
    augment_dim
    args
    kwargs
end

function NeuralODE(model, tspan, args...; augment_dim=nothing, kwargs...)
    return NeuralODE(model, tspan, augment_dim, args, kwargs)
end

function (node::NeuralODE)(x::AbstractArray{T, N}, ps, st) where {T, N}
    model = StatefulLuxLayer(node.model, nothing, st)

    dudt(u, p, t) = model(u, p)

    ff = ODEFunction{false}(dudt)

    u0 = node.augment_dim === nothing ? x :
         cat(x, zeros_like(x, node.augment_dim..., size(x, N)); dims=Val(N - 1))

    prob = ODEProblem(ff, u0, node.tspan, ps; node.kwargs...)

    return solve(prob, node.args...; node.kwargs...), model.st
end

# Hamiltonian Neural ODE
function NeuralHamiltonianODE(model, tspan, args...; gradient_ad=AutoZygote(), kwargs...)
    model isa HamiltonianNN || (model = HamiltonianNN(model, gradient_ad))
    return NeuralODE(model, tspan, args...; kwargs...)
end

# Stabilized Neural ODE
@concrete struct StabilizedNeuralODE{G} <: AbstractManifoldNeuralODE
    model
    g::G
    γ
    tspan
    jacobian_ad
    manifold_jacobian
    augment_dim
    args
    kwargs
end

function StabilizedNeuralODE(model, g::G, γ, tspan, args...; augment_dim=nothing,
        jacobian_ad=AutoForwardDiff(), manifold_jacobian=nothing, kwargs...) where {G}
    return StabilizedNeuralODE(
        model, g, γ, tspan, jacobian_ad, manifold_jacobian, augment_dim, args, kwargs)
end

function (node::StabilizedNeuralODE{G})(x::AbstractArray{T, N}, ps, st) where {G, T, N}
    model = StatefulLuxLayer(node.model, nothing, st)

    dudt(u, p, t) = model(u, p)

    u0 = node.augment_dim === nothing ? x :
         cat(x, zeros_like(x, node.augment_dim..., size(x, N)); dims=Val(N - 1))

    g = @closure (u, p, t) -> node.g(u, p, t) .- node.g(x, p, t)

    ff = StabilizedODEFunction(ODEFunction{false}(dudt), g, node.γ; node.augment_dim,
        node.manifold_jacobian, node.jacobian_ad)
    prob = ODEProblem(ff, u0, node.tspan, ps; node.kwargs...)

    return solve(prob, node.args...; node.kwargs...), model.st
end

# Manifold Projected Neural ODE
@concrete struct ManifoldProjectedNeuralODE{PG, G, C} <: AbstractManifoldNeuralODE
    model
    g::G
    tspan
    augment_dim
    callback_fn::C
    args
    kwargs
end

function _update_tspan_saveat(pg::ManifoldProjectedNeuralODE{PG}, tspan, saveat) where {PG}
    kwargs = merge(NamedTuple(pg.kwargs), (; saveat=saveat))
    return ManifoldProjectedNeuralODE{PG}(
        pg.model, pg.g, tspan, pg.augment_dim, pg.callback_fn, pg.args, kwargs)
end

function ManifoldProjectedNeuralODE(model, g::G, tspan, args...;
        projection_alg::Type{PAlg}=SingleFactorizeManifoldProjection{true},
        jacobian_ad=AutoForwardDiff(), manifold_jacobian=nothing, projection_kwargs=(;),
        callback=nothing, sensealg=InterpolatingAdjoint(; autojacvec=ZygoteVJP()),
        augment_dim=nothing, kwargs...) where {G, PAlg}
    cb_proj = @closure g -> PAlg(
        g; jacobian_ad, manifold_jacobian, save=false, projection_kwargs...)
    cb_fn = callback === nothing ? cb_proj :
            @closure g -> SciMLBase.CallbackSet(callback, cb_proj(g))
    return ManifoldProjectedNeuralODE{_no_param_gradient(PAlg)}(
        model, g, tspan, augment_dim, cb_fn, args, merge(NamedTuple(kwargs), (; sensealg)))
end

function (node::ManifoldProjectedNeuralODE{PG, G, C})(
        x::AbstractArray{T, N}, ps, st) where {C, G, PG, T, N}
    model = StatefulLuxLayer(node.model, nothing, st)

    dudt(u, p, t) = model(u, p)

    ff = ODEFunction{false}(dudt)

    u0 = node.augment_dim === nothing ? x :
         cat(x, zeros_like(x, node.augment_dim..., size(x, N)); dims=Val(N - 1))

    # Use the initial condition to only get the initial manifold value and don't propagate
    # the gradient through the initial condition
    # TODO: Maybe we need to do it for the other AD backends as well?
    x_ = eltype(x) <: ForwardDiff.Dual ? ForwardDiff.value.(x) : x
    g = @closure (u, p, t) -> node.g(u, p, t) .- node.g(x_, p, t)

    prob = ODEProblem(ff, u0, node.tspan, ps; callback=node.callback_fn(g), node.kwargs...)

    return solve(prob, node.args...; node.kwargs...), model.st
end
