# Hamiltonian Neural Networks based off
# https://github.com/SciML/DiffEqFlux.jl/blob/master/src/hnn.jl
@kwdef @concrete struct HamiltonianNN <: AbstractExplicitContainerLayer{(:model,)}
    model
    gradient_ad = AutoZygote()
end

function (hnn::HamiltonianNN)(x, ps, st)
    model = StatefulLuxLayer(hnn.model, nothing, st)
    ℋ = batched_gradient(hnn.gradient_ad, sum ∘ model, x, ps)
    dp, dq = _split_augmented_state(ℋ, size(ℋ, ndims(ℋ) - 1) ÷ 2)
    return cat(dq, -dp; dims=Val(ndims(x) - 1)), model.st
end

function NeuralHamiltonianODE(model, tspan, args...; gradient_ad = AutoZygote(),
        kwargs...)
    model isa HamiltonianNN || (model = HamiltonianNN(model, gradient_ad))
    return NeuralODE(model, tspan, args...; kwargs...)
end
