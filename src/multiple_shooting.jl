function multiple_shooting(
    model::AbstractNeuralODE, ps, st, target, tsteps; nshoots=5, λ=100
)
    @assert nshoots > 1
    @assert length(tsteps) == length(target)

    t0, t1 = model.tspan
    T = promote_type(typeof(t0), typeof(t1))
    tsteps = T.(tsteps)

    datasize = length(tsteps)
    ranges = group_ranges(datasize, (datasize + 1) ÷ nshoots)

    @set! st.multiple_shooting = true

    fold_op =
        let model = ArbitraryTimeNeuralODE(model), ps = ps, target = target, tsteps = tsteps
            ((sols_tsteps_list, st), rg) -> begin
                y, saveat, stₙ = multiple_shooting_map_fn(rg, model, ps, st, target, tsteps)
                sols_tsteps_list === nothing && return (y, saveat), stₙ
                return vcat(sols_tsteps_list, [(y, saveat)]), stₙ
            end
        end

    sols_tsteps, stₙ = LuxOps.foldl_init(fold_op, ranges, (nothing, st))

    sol, collocation_loss = generate_consistent_multiple_shooting_solution(
        sols_tsteps, target
    )

    data_loss = mapreduce(+, sol.u, target) do ŷ, y
        ŷ = view(ŷ, axes(y)...)
        return MSELoss()(ŷ, y)
    end

    @set! stₙ.multiple_shooting = false

    return data_loss + λ * collocation_loss, sol, (; data_loss, collocation_loss), stₙ
end

function multiple_shooting_map_fn(rg, model::ArbitraryTimeNeuralODE, ps, st, target, tsteps)
    tsteps′ = tsteps[rg]
    y, stₙ = model((target[rg[1]], tsteps′), ps, st)
    return y, tsteps′, stₙ
end

function group_ranges(datasize::Integer, groupsize::Integer)
    if 2 ≤ groupsize ≤ datasize
        return [
            i:min(datasize, i + groupsize - 1) for i in 1:(groupsize - 1):(datasize - 1)
        ]
    end
    throw(
        DomainError(
            groupsize,
            "datasize must be positive and groupsize must to be within [2, datasize]",
        ),
    )
end

function generate_consistent_multiple_shooting_solution(sols_tsteps, targets)
    return generate_consistent_multiple_shooting_solution(
        first.(sols_tsteps), last.(sols_tsteps), targets
    )
end

function generate_consistent_multiple_shooting_solution(sols, tsteps, target)
    loss_fn = MSELoss()

    if any(!SciMLBase.successful_retcode ∘ Base.Fix2(getproperty, :retcode), sols)
        @warn "Multiple shooting failed. Returning zero predictions."

        z0 = zero(first(target))
        predictions = mapreduce(vcat, enumerate(sols)) do ((i, sol),)
            solₙ = if length(sol.t) == length(tsteps[i])
                sol
            else
                vcat(sol.u, [z0 for _ in 1:(length(tsteps[i]) - length(sol.t))])
            end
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
            last_sol = view(last(last(sols).u), axes(target[end])...)
            collocation_loss += loss_fn(last_sol, target[end])
        end

        return full_sol, collocation_loss ./ (length(sols) + 1)
    end

    predictions = mapreduce(
        ((i, sol),) -> i == length(sols) ? sol.u : sol.u[1:(end - 1)], vcat, enumerate(sols)
    )
    ts = mapreduce(
        ((i, sol),) -> i == length(sols) ? sol.t : sol.t[1:(end - 1)], vcat, enumerate(sols)
    )
    full_sol = NeuralODESolution(predictions, ts, ReturnCode.Success)

    collocation_loss = eltype(first(predictions))(0)
    for i in (firstindex(sols) + 1):lastindex(sols)
        collocation_loss += loss_fn(first(sols[i].u), last(sols[i - 1].u))
    end
    last_sol = view(last(last(sols).u), axes(target[end])...)
    collocation_loss += loss_fn(last_sol, target[end])

    return full_sol, collocation_loss ./ (length(sols) + 1)
end
