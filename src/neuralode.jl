@concrete struct NeuralODE <: AbstractManifoldNeuralODE
    model
    tspan
    args
    kwargs
end

NeuralODE(model, tspan, args...; kwargs...) = NeuralODE(model, tspan, args, kwargs)

function (node::NeuralODE)(x, ps, st)
    model = StatefulLuxLayer(node.model, nothing, st)

    dudt(u, p, t) = model(u, p)

    ff = ODEFunction{false}(dudt)
    prob = ODEProblem(ff, x, node.tspan, ps; node.kwargs...)

    return solve(prob, node.args...; node.kwargs...), model.st
end
