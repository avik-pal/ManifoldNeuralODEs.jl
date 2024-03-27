@views function multiple_shooting(
        model::Lux.StatefulLuxLayer, ps, target, tsteps; n_shoots=5, λ=100.0f0)
    t0, tf = model.model.tspan
    T = promote_type(typeof(t0), typeof(tf))
    tsteps = T.(tsteps)
    λ = T(λ)

    datasize = length(tsteps)
    ranges = _group_ranges(datasize, (datasize + 1) ÷ n_shoots)

    sols = map(ranges) do rg
        _tspan = (tsteps[rg[1]], tsteps[rg[end]])
        _saveat = tsteps[rg]

        node_model = model.model
        node_model = @set node_model.tspan = _tspan
        node_model = @set node_model.kwargs = merge(NamedTuple(node_model.kwargs), (; saveat=_saveat))
        _model = Lux.StatefulLuxLayer(node_model, model.ps, model.st)

        # _model = @set model.model.tspan = _tspan
        # _model = @set _model.model.kwargs = merge(
        #     NamedTuple(_model.kwargs), (; saveat=_saveat))
        _u0 = target[rg[1]]
        # FIXME: RAT  has a bug in solution indexing rrule
        return _model(_u0, ps).u
    end

    predictions = mapreduce(
        ((i, sol),) -> i == length(ranges) ? sol : sol[1:(end - 1)], vcat, enumerate(sols))

    loss = T(0)
    for i in 2:length(sols)
        loss += mean(abs2, sols[i][1] .- sols[i - 1][end])
    end
    return predictions, λ * loss / n_shoots
end

function _group_ranges(datasize::Integer, groupsize::Integer)
    2 <= groupsize <= datasize || throw(DomainError(groupsize,
        "datasize must be positive and groupsize must to be within [2, datasize]"))
    return [i:min(datasize, i + groupsize - 1) for i in 1:(groupsize - 1):(datasize - 1)]
end
