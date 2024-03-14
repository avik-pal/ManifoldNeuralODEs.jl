@views function multiple_shooting(
        model::AbstractNeuralODE, ps, st, target, tsteps; n_shoots=5, λ=100.0f0)
    # NOTE: For non-empty `st` this will give incorrect results
    t0, tf = model.tspan
    T = promote_type(typeof(t0), typeof(tf))
    tsteps = T.(tsteps)
    λ = T(λ)

    datasize = length(tsteps)
    ranges = _group_ranges(datasize, (datasize + 1) ÷ n_shoots)

    sols = map(ranges) do rg
        _tspan = (tsteps[rg[1]], tsteps[rg[end]])
        _saveat = tsteps[rg]
        _model = @set model.tspan = _tspan
        _model = @set _model.kwargs = merge(NamedTuple(_model.kwargs), (; saveat=_saveat))
        _u0 = target[rg[1]]
        # FIXME: RAT  has a bug in solution indexing rrule
        return first(_model(_u0, ps, st)).u
    end

    predictions = mapreduce(((i, sol),) -> i == length(ranges) ? sol : sol[1:(end - 1)],
        vcat, enumerate(sols))

    # any(x -> !SciMLBase.successful_retcode(x.retcode), sols) && return predictions, T(Inf)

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
