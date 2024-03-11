@concrete struct NeuralODE <: AbstractManifoldNeuralODE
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
