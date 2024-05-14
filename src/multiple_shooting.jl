@views function multiple_shooting(model, ps, st, target, tsteps; n_shoots=5, λ=100.0f0)
    return multiple_shooting(StatefulLuxLayer(model, st), ps, target, tsteps; n_shoots, λ)
end

@inline function __fast_map(f::F, ranges, args...) where {F}
    # return tmap(r -> f(r, args...), ranges)
    __f = r -> f(r, args...)
    y1 = __f(first(ranges))
    y = Vector{typeof(y1)}(undef, length(ranges))
    y[1] = y1
    # @batch
    @tasks for i in 2:length(ranges)
        y[i] = __f(ranges[i])
    end
    return y
end

@inline function __fast_map_simple(f::F, ranges, args...) where {F}
    return map(r -> f(r, args...), ranges)
end

# Here we know that the function is not stateful
function CRC.rrule(cfg::CRC.RuleConfig{>:CRC.HasReverseMode}, ::typeof(__fast_map),
        f::F, ranges, model, ps, target, tsteps) where {F}
    ys = Vector{Any}(undef, length(ranges))
    pb_fs = Vector{Any}(undef, length(ranges))
    __f = r -> f(r, model, ps, target, tsteps)

    # @tasks
    for i in 1:length(ranges)
        res = CRC.rrule_via_ad(cfg, f, ranges[i], model, ps, target, tsteps)
        ys[i] = res[1]
        pb_fs[i] = res[2]
    end

    ∇fast_map = Δ -> begin
        # ∂ps_s = Vector{typeof(ps)}(undef, length(pb_fs))
        # tasks = [Threads.@spawn(∂ps_s[$i] = pb_fs[$i](Δ[$i])[4]) for i in 1:length(pb_fs)]
        # fetch.(tasks)
        # ∂ps = reduce(+, ∂ps_s)

        ∂ps = mapreduce((__f, Δ_partial) -> __f(Δ_partial)[4], +, pb_fs, Δ)

        return (NoTangent(), NoTangent(), NoTangent(),
            NoTangent(), ∂ps, NoTangent(), NoTangent())
    end

    return ys, ∇fast_map
end

function multiple_shooting_map_fn(rg, model, ps, target, tsteps)
    tspan = (tsteps[rg[1]], tsteps[rg[end]])
    saveat = tsteps[rg]
    model_ = _update_tspan_saveat(model, tspan, saveat)
    u0 = target[rg[1]]
    return model_(u0, ps).u # FIXME: RAT  has a bug in solution indexing rrule
end

@views function multiple_shooting(
        model::StatefulLuxLayer, ps, target, tsteps; n_shoots=5, λ=100)
    t0, tf = model.st.tspan
    T = promote_type(typeof(t0), typeof(tf))
    tsteps = T.(tsteps)
    λ = T(λ)

    datasize = length(tsteps)
    ranges = _group_ranges(datasize, (datasize + 1) ÷ n_shoots)

    sols = __fast_map(multiple_shooting_map_fn, ranges, model, ps, target, tsteps)
    # sols = __fast_map_simple(multiple_shooting_map_fn, ranges, model, ps, target, tsteps)

    failed = any(i -> length(sols[i]) != length(ranges[i]), 1:length(ranges))

    if failed
        @warn "Multiple shooting failed. Returning zero predictions." maxlog=1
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
            loss += mean(abs, sols[i][1] .- sols[i - 1][end])
        end
        if length(sols[end]) == length(ranges[end])
            counter += 1
            loss += mean(abs, sols[end][end] .- target[end])
        end
        return predictions, λ * loss / ifelse(counter == 0, 1, counter)
    end

    predictions = mapreduce(
        ((i, sol),) -> i == length(ranges) ? sol : sol[1:(end - 1)], vcat, enumerate(sols))

    # TODO: Fix for augmented case
    loss = T(0)
    for i in 2:length(sols)
        loss += mean(abs, sols[i][1] .- sols[i - 1][end])
    end
    loss += mean(abs, sols[end][end] .- target[end])
    return predictions, λ * loss / (n_shoots + 1)
end

function _update_tspan_saveat(model::StatefulLuxLayer, _tspan, _saveat)
    @set! model.st.tspan = _tspan
    @set! model.st.₋₋₋kwargs₋₋₋.kwargs[:saveat] = _saveat
    if haskey(model.st.₋₋₋kwargs₋₋₋.kwargs, :tstops)
        @set! model.st.₋₋₋kwargs₋₋₋.kwargs[:tstops] = _saveat
    end
    return model
end

CRC.@non_differentiable _update_tspan_saveat(::Any...)

function _group_ranges(datasize::Integer, groupsize::Integer)
    2 <= groupsize <= datasize || throw(DomainError(groupsize,
        "datasize must be positive and groupsize must to be within [2, datasize]"))
    return [i:min(datasize, i + groupsize - 1) for i in 1:(groupsize - 1):(datasize - 1)]
end
