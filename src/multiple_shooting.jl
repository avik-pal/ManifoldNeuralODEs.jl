@views function multiple_shooting(
        model::AbstractNeuralODE, ps, st, target, tsteps; n_shoots=5, λ=100.0f0)
    # NOTE: For non-empty `st` this will give incorrect results use the other signature if
    #       this doesn't hold true
    return multiple_shooting(StatefulLuxLayer(model, st), ps, target, tsteps; n_shoots, λ)
end

@views function multiple_shooting(model::StatefulLuxLayer{FT, <:AbstractNeuralODE},
        ps, target, tsteps; n_shoots=5, λ=100) where {FT}
    t0, tf = model.model.tspan
    T = promote_type(typeof(t0), typeof(tf))
    tsteps = T.(tsteps)
    λ = T(λ)

    datasize = length(tsteps)
    ranges = _group_ranges(datasize, (datasize + 1) ÷ n_shoots)

    map_fn = @closure rg -> begin
        _tspan = (tsteps[rg[1]], tsteps[rg[end]])
        _saveat = tsteps[rg]
        _model = _update_tspan_saveat(model, _tspan, _saveat)
        _u0 = target[rg[1]]
        return _model(_u0, ps).u # FIXME: RAT  has a bug in solution indexing rrule
    end
    sols = map(map_fn, ranges)

    failed = any(i -> length(sols[i]) != length(ranges[i]), 1:length(ranges))
    if failed
        z0 = zero(first(target))
        predictions = mapreduce(
            ((i, sol),) -> begin
                _sol = length(sol) == length(ranges[i]) ? sol :
                       vcat(sol, [z0 for _ in 1:(length(ranges[i]) - length(sol))])
                i == length(ranges) ? _sol : _sol[1:(end - 1)]
            end,
            vcat,
            enumerate(sols))

        loss = T(0)
        counter = 0
        for i in 2:length(sols)
            (length(sols[i]) != length(ranges[i]) ||
             length(sols[i - 1]) != length(ranges[i - 1])) && continue
            counter += 1
            loss += mean(abs2, sols[i][1] .- sols[i - 1][end])
        end
        if length(sols[end]) == length(ranges[end])
            counter += 1
            loss += mean(abs2, sols[end][end] .- target[end])
        end

        return predictions, λ * loss / ifelse(counter == 0, 1, counter)
    end

    predictions = mapreduce(
        ((i, sol),) -> i == length(ranges) ? sol : sol[1:(end - 1)], vcat, enumerate(sols))

    # TODO: Fix for augmented case
    loss = T(0)
    for i in 2:length(sols)
        loss += mean(abs2, sols[i][1] .- sols[i - 1][end])
    end
    loss += mean(abs2, sols[end][end] .- target[end])
    return predictions, λ * loss / (n_shoots + 1)
end

function _update_tspan_saveat(model::StatefulLuxLayer{FT}, _tspan, _saveat) where {FT}
    return StatefulLuxLayer(_update_tspan_saveat(model.model, _tspan, _saveat), model.ps,
        ifelse(FT, model.st, model.st_any); st_fixed_type=Val(FT))
end

CRC.@non_differentiable _update_tspan_saveat(::Any...)

function _group_ranges(datasize::Integer, groupsize::Integer)
    2 <= groupsize <= datasize || throw(DomainError(groupsize,
        "datasize must be positive and groupsize must to be within [2, datasize]"))
    return [i:min(datasize, i + groupsize - 1) for i in 1:(groupsize - 1):(datasize - 1)]
end
