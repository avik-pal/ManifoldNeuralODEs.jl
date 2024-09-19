function multiple_shooting(model::StatefulLuxLayer, ps, target, tsteps; nshoots=5, λ=100)
    @assert nshoots > 1
    @assert length(tsteps) == length(target)

    t0, t1 = model.model.tspan
    T = promote_type(typeof(t0), typeof(t1))
    tsteps = T.(tsteps)

    datasize = length(tsteps)
    ranges = group_ranges(datasize, (datasize + 1) ÷ nshoots)

    fn = @closure rg -> multiple_shooting_map_fn(rg, model, ps, target, tsteps)
    sols_tsteps = map(fn, ranges)  # TODO: use threading here?? Might end up oversubscribing

    sol, collocation_loss = generate_consistent_multiple_shooting_solution(
        sols_tsteps, target)

    data_loss = mapreduce(MSELoss(), +, sol.u, target)

    return data_loss + λ * collocation_loss, sol, (; data_loss, collocation_loss)
end

function multiple_shooting_map_fn(rg, model::StatefulLuxLayer, ps, target, tsteps)
    tspan = (tsteps[rg[1]], tsteps[rg[end]])
    saveat = tsteps[rg]
    @set! model.model.tspan = tspan
    @set! model.model.kwargs = (; model.model.kwargs..., saveat)
    return model(target[rg[1]], ps), saveat
end

function group_ranges(datasize::Integer, groupsize::Integer)
    if 2 ≤ groupsize ≤ datasize
        return [i:min(datasize, i + groupsize - 1)
                for i in 1:(groupsize - 1):(datasize - 1)]
    end
    throw(DomainError(groupsize,
        "datasize must be positive and groupsize must to be within [2, datasize]"))
end

function generate_consistent_multiple_shooting_solution(sols_tsteps, targets)
    return generate_consistent_multiple_shooting_solution(
        first.(sols_tsteps), last.(sols_tsteps), targets)
end

function generate_consistent_multiple_shooting_solution(sols, tsteps, target)
    loss_fn = MSELoss()

    if any(!SciMLBase.successful_retcode ∘ Base.Fix2(getproperty, :retcode), sols)
        @warn "Multiple shooting failed. Returning zero predictions."

        z0 = zero(first(target))
        predictions = mapreduce(vcat, enumerate(sols)) do ((i, sol),)
            solₙ = length(sol.t) == length(tsteps[i]) ? sol :
                   vcat(sol.u, [z0 for _ in 1:(length(tsteps[i]) - length(sol.t))])
            return i == length(sols) ? solₙ : solₙ[1:(end - 1)]
        end
        ts = mapreduce(vcat, enumerate(tsteps)) do ((i, ts),)
            return i == length(sols) ? ts : ts[1:(end - 1)]
        end
        full_sol = NeuralODESolution(predictions, ts, ReturnCode.Failure)

        collocation_loss = eltype(first(predictions))(0)
        for i in (firstindex(sols) + 1):lastindex(sols)
            if SciMLBase.successful_retcode(sols[i - 1].retcode)
                collocation_loss += loss_fn(first(sols[i].u), last(sols[i - 1].u))
            end
        end
        if SciMLBase.successful_retcode(sols[end].retcode)
            collocation_loss += loss_fn(last(last(sols).u), target[end]) # TODO: augmentation case?
        end

        return full_sol, collocation_loss ./ (length(sols) + 1)
    end

    predictions = mapreduce(((i, sol),) -> i == length(sols) ? sol.u : sol.u[1:(end - 1)],
        vcat, enumerate(sols))
    ts = mapreduce(((i, sol),) -> i == length(sols) ? sol.t : sol.t[1:(end - 1)],
        vcat, enumerate(sols))
    full_sol = NeuralODESolution(predictions, ts, ReturnCode.Success)

    collocation_loss = eltype(first(predictions))(0)
    for i in (firstindex(sols) + 1):lastindex(sols)
        collocation_loss += loss_fn(first(sols[i].u), last(sols[i - 1].u))
    end
    collocation_loss += loss_fn(last(last(sols).u), target[end])  # TODO: augmentation case?

    return full_sol, collocation_loss ./ (length(sols) + 1)
end
