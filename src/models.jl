@concrete struct ArbitraryTimeNeuralODE <: LuxCore.AbstractLuxWrapperLayer{:node}
    node <: AbstractNeuralODE
end

function (node::ArbitraryTimeNeuralODE)((x, ts), ps, st)
    internal_node = update_ts(node.node, ts)
    return internal_node(x, ps, st)
end

update_ts(node::AbstractNeuralODE, ::Nothing) = node

function update_ts(node::AbstractNeuralODE, ts::Tuple)
    @set! node.tspan = ts
    return node
end

function update_ts(node::AbstractNeuralODE, ts)
    @set! node.tspan = (ts[1], ts[end])
    @set! node.kwargs = (; node.kwargs..., saveat=ts, tstops=ts)
    return node
end

@concrete struct SecondOrderDynamics <: LuxCore.AbstractLuxWrapperLayer{:model}
    model
end

function (model::SecondOrderDynamics)(x::AbstractArray, ps, st)
    @assert iseven(size(x, 1)) "The input must be of even length!"
    positions = selectdim(x, 1, ((size(x, 1) ÷ 2) + 1):size(x, 1))
    pred, stₙ = model.model(x, ps, st)
    velocities = selectdim(pred, 1, 1:(size(x, 1) ÷ 2))
    return vcat(positions, velocities), stₙ
end
