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

    ff = StabilizedODEFunction(ODEFunction{false}(dudt), node.g, node.γ; node.augment_dim,
        node.manifold_jacobian, node.jacobian_ad)
    prob = ODEProblem(ff, u0, node.tspan, ps; node.kwargs...)

    return solve(prob, node.args...; node.kwargs...), model.st
end

# Manifold Projected Neural ODE
function ManifoldProjectedNeuralODE(model, g::G, tspan, args...;
        projection_alg::Type{PAlg}=SingleFactorizeManifoldProjection,
        jacobian_ad=AutoForwardDiff(), manifold_jacobian=nothing, projection_kwargs=(;),
        callback=nothing, sensealg=InterpolatingAdjoint(; autojacvec=ZygoteVJP()),
        kwargs...) where {G, PAlg}
    cb_proj = PAlg(g; jacobian_ad, manifold_jacobian, save = false, projection_kwargs...)
    cb = callback === nothing ? cb_proj : SciMLBase.CallbackSet(callback, cb_proj)
    sensealg = ManifoldGradientFreeAdjoint(sensealg)
    return NeuralODE(model, tspan, args...; callback=cb, sensealg, kwargs...)
end
