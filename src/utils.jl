function fill_like(x::AbstractArray, v, ::Type{T}, dims...) where {T}
    return fill!(similar(x, T, dims...), v)
end
fill_like(x::AbstractArray, v, dims...) = fill_like(x, v, eltype(x), dims...)

function zeros_like(x::AbstractArray, ::Type{T}, dims...) where {T}
    return fill_like(x, zero(T), T, dims...)
end
zeros_like(x::AbstractArray, dims...) = zeros_like(x, eltype(x), dims...)

function ones_like(x::AbstractArray, ::Type{T}, dims...) where {T}
    return fill_like(x, one(T), T, dims...)
end
ones_like(x::AbstractArray, dims...) = ones_like(x, eltype(x), dims...)

CRC.@non_differentiable fill_like(::Any...)
CRC.@non_differentiable zeros_like(::Any...)
CRC.@non_differentiable ones_like(::Any...)

@concrete struct ArrayWithTime{T,N} <: AbstractArray{T,N}
    array <: AbstractArray
    time <: Real
end

ArrayWithTime(x::AbstractArray{T,N}, time) where {T,N} = ArrayWithTime{T,N}(x, time)

Functors.@functor ArrayWithTime

function LuxCore.apply(m::LuxCore.AbstractLuxLayer, x::ArrayWithTime, ps, st)
    y, stₙ = LuxCore.apply(m, x.array, ps, st)
    return ArrayWithTime(y, x.time), stₙ
end

@kwdef struct AnyWrapper
    val::Any = nothing
end

function split_augmented_state(x::AbstractArray{T,N}, dim::Int) where {T,N}
    D = size(x, N - 1) - dim
    x₁ = x[ntuple(Returns(Colon()), N - 2)..., 1:D, :]
    x₂ = x[ntuple(Returns(Colon()), N - 2)..., (D + 1):size(x, N - 1), :]
    return x₁, x₂
end

function split_augmented_state(x::AbstractArray{T,N}, ::Nothing) where {T,N}
    return x, similar(x, zeros(Int, N - 1)..., size(x, N))
end

default_abstol(::Type{T}) where {T} = real(oneunit(T)) * (eps(real(one(T))))^(4//5)

@concrete struct NeuralODESolution
    u
    t
    retcode::ReturnCode.T
end

function Base.show(io::IO, m::MIME"text/plain", sol::NeuralODESolution)
    println(io, summary(sol), ":")
    print("t: ")
    show(io, m, sol.t)
    print("\nu: ")
    return show(io, m, sol.u)
end

function Base.summary(sol::NeuralODESolution)
    return "NeuralODESolution [Retcode: $(sol.retcode)] with state-size \
            $(size(first(sol.u))) and $(length(sol.u)) time-steps"
end

function Base.convert(::Type{T}, sol::NeuralODESolution) where {T<:AbstractArray}
    return convert(T, stack(sol.u; dims=ndims(first(sol.u))))
end

get_sol_stats(sol::ODESolution) = sol.stats
function get_sol_stats(sol::AbstractArray)
    @warn "`get_sol_stats` is not defined for arrays of type: $(typeof(sol)). Returning \
           `nothing`."
    return nothing
end

get_retcode(sol::ODESolution) = sol.retcode
function get_retcode(sol::AbstractArray)
    @warn "`get_retcode` is not defined for arrays of type: $(typeof(sol)). Returning \
           `ReturnCode.Default`."
    return ReturnCode.Default
end

function ancestor(x)
    parent(x) === x && return x
    return ancestor(parent(x))
end

function unique_points(sol::ODESolution; kwargs...)
    res, t, _ = unique_points(sol.u, sol.t, sol.prob.tspan; kwargs...)
    return res, t
end

function unique_points(u_initial, t_initial, tspan; saveat=nothing, kwargs...)
    saveat isa Number && (saveat = first(tspan):saveat:last(tspan))
    t = saveat !== nothing ? eltype(t_initial).(saveat) : unique(t_initial)
    res = Vector{eltype(u_initial)}(undef, length(t))
    idxs = Vector{Int}(undef, length(t))
    idx_search_end = length(t_initial)
    for (i, tᵢ) in enumerate(reverse(t))
        idx = searchsortedlast(view(t_initial, 1:idx_search_end), tᵢ)
        if idx != 0 && t_initial[idx] ≈ tᵢ
            res[end - i + 1] = u_initial[idx]
            idxs[end - i + 1] = idx
            idx_search_end = idx
        elseif idx + 1 ≤ length(t_initial) && t_initial[idx + 1] ≈ tᵢ
            res[end - i + 1] = u_initial[idx + 1]
            idxs[end - i + 1] = idx + 1
            idx_search_end = idx + 1
        end
    end
    bad_idx_start = findfirst(!Base.Fix1(isassigned, res), eachindex(res))
    bad_idx_start === nothing && return res, t, idxs
    @warn "`unique_points` found $(bad_idx_start - 1) unique points instead of \
           $(length(t))."
    resize!(res, bad_idx_start - 1)
    resize!(idxs, bad_idx_start - 1)
    resize!(t, bad_idx_start - 1)
    return res, t, idxs
end

function CRC.rrule(::typeof(unique_points), sol::ODESolution; kwargs...)
    u_initial, t_initial = sol.u, sol.t
    res, t, idxs = unique_points(u_initial, t_initial, sol.prob.tspan; kwargs...)
    function ∇unique_points((Δres′, Δt′))
        Δres, Δt = CRC.unthunk(Δres′), CRC.unthunk(Δt′)
        ∂u_initial = zero.(u_initial)
        ∂t_initial = zero(t_initial)
        for (i, idx) in enumerate(idxs)
            if !(Δres[i] isa NoTangent || Δres[i] isa ZeroTangent)
                ∂u_initial[idx] = Δres[i]
            end
            if !(Δt[i] isa NoTangent || Δt[i] isa ZeroTangent)
                ∂t_initial[idx] = Δt[i]
            end
        end
        ∂sol = SciMLBase.build_solution(sol.prob, sol.alg, ∂t_initial, ∂u_initial)
        return NoTangent(), ∂sol
    end
    return (res, t), ∇unique_points
end

function merge_stats(stats1, stats2)
    stats1 === nothing && return stats2
    stats2 === nothing && return stats1
    return merge(stats1, stats2)
end

function split_data_into_overlapping_batches(
    ode_data::Vector{<:AbstractArray},
    time_data::Vector{<:Number},
    time_length_each::Integer,
    tjump::Integer,
)
    # XXX: should we do a stochastic split here?
    X_data, t_data, target_data = (
        eltype(ode_data)[], typeof(time_data)[], typeof(ode_data)[]
    )
    for start_idx in 1:tjump:(length(time_data) - time_length_each)
        push!(X_data, ode_data[start_idx])
        push!(t_data, time_data[start_idx:(start_idx + time_length_each - 1)])
        push!(target_data, ode_data[start_idx:(start_idx + time_length_each - 1)])
    end
    if !isequal(last(last(t_data)), last(time_data))
        idx = length(time_data) - time_length_each + 1
        push!(X_data, ode_data[idx])
        push!(t_data, time_data[idx:(idx + time_length_each - 1)])
        push!(target_data, ode_data[idx:(idx + time_length_each - 1)])
    end
    return X_data, t_data, target_data
end

function compute_mse_loss(
    pred_data::AbstractVector{<:AbstractArray},
    target_data::AbstractVector{<:AbstractArray};
    extra_weight_on_last=false,
)
    loss = mapreduce(+, pred_data, view(target_data, 1:length(pred_data))) do ŷ, y
        ŷ = view(ŷ, axes(y)...)
        return MSELoss()(ŷ, y)
    end
    if !(extra_weight_on_last isa Bool) || extra_weight_on_last
        loss += MSELoss()(last(pred_data), last(target_data)) * extra_weight_on_last
    end
    return loss / length(pred_data)
end

function batched_3d_to_matrix(x::AbstractArray{T, 3}) where {T}
    M, N, B = size(x)
    y = zeros(T, M * B, N * B)
    i, j = 1, 1
    @inbounds for k in 1:B
        y[i:(i + M - 1), j:(j + N - 1)] .= x[:, :, k]
        i += M
        j += N
    end
    return y
end

# some batched functions
module BatchedOps

using FastClosures: @closure
using LinearAlgebra: LinearAlgebra
using Lux: Lux, LuxOps
using LuxLib: LuxLib
using NNlib: NNlib
using Tracker: Tracker, TrackedArray
using Zygote: Zygote
using LinearAlgebra: LinearAlgebra

@inline break_tuple(f, (a, b)) = f(a, b)

@inline cat1(x, y) = vcat(x, y)
@inline cat2(x, y) = hcat(x, y)
for i in 3:10
    fname = Symbol("cat", i)
    @eval @inline $(fname)(x, y) = cat(x, y; dims=$(Val(i)))
end

@generated function map(f::F, X::AbstractArray{T,N}) where {F,T,N}
    cat_fn = Symbol("cat", N)
    return quote
        Xᵢ, Xᵣ = Iterators.peel(batchview(X))
        proto′ = f(Xᵢ)
        proto = Base.reshape(proto′, size(proto′)..., 1)
        return Base.mapfoldl(f, $(cat_fn), Xᵣ; init=proto)
    end
end

@generated function map(
    f::F, X::AbstractArray{T,N}, Y::AbstractArray{T2,N2}
) where {F,T,N,T2,N2}
    cat_fn = Symbol("cat", N)
    return quote
        Xᵢ, Xᵣ = Iterators.peel(batchview(X))
        Yᵢ, Yᵣ = Iterators.peel(batchview(Y))
        proto′ = f(Xᵢ, Yᵢ)
        nsz = (size(proto′)..., 1)
        proto = Base.reshape(proto′, nsz)
        return Base.mapfoldl(Base.Fix1(break_tuple, f), $(cat_fn), zip(Xᵣ, Yᵣ); init=proto)
    end
end

batchview(x::AbstractArray{T,N}) where {T,N} = LuxOps.eachslice(x, Val(N))

pinv(x::AbstractArray{T,3}) where {T} = map(LinearAlgebra.pinv, x)

inv(x::AbstractArray{T,3}) where {T} = map(LinearAlgebra.inv, x)

reshape(x::AbstractArray, dims...) = Base.reshape(x, dims..., size(x, ndims(x)))

vec(x::AbstractArray) = reshape(x, :)

adjoint(x::AbstractArray{T,3}) where {T} = NNlib.BatchedAdjoint(x)

transpose(x::AbstractArray{T,3}) where {T} = NNlib.BatchedTranspose(x)

struct GenericBatchedFactorization{T}
    fact::Vector{T}
end

Base.size(f::GenericBatchedFactorization) = (Base.size(first(f.fact))..., length(f.fact))
function Base.size(f::GenericBatchedFactorization, i)
    i == 3 && return length(f.fact)
    return Base.size(first(f.fact), i)
end

for op in (:cholesky!, :lu!, :qr!)
    @eval function $(op)(x::AbstractArray{T,3}) where {T}
        return GenericBatchedFactorization(Base.map(LinearAlgebra.$(op), batchview(x)))
    end
end

function factorize(x::AbstractArray{T,3}) where {T}
    return GenericBatchedFactorization(Base.map(LinearAlgebra.factorize, batchview(x)))
end

function LinearAlgebra.:\(x::GenericBatchedFactorization, y::AbstractMatrix)
    return stack(x.fact, batchview(y)) do Fᵢ, yᵢ
        return Fᵢ \ yᵢ
    end
end

function LinearAlgebra.ldiv!(x::GenericBatchedFactorization, y::AbstractMatrix)
    foreach(x.fact, batchview(y)) do Fᵢ, yᵢ
        LinearAlgebra.ldiv!(Fᵢ, yᵢ)
    end
    return y
end

function ldiv!!(x::GenericBatchedFactorization, y::AbstractMatrix)
    if size(x, 1) == size(x, 2) # Square matrix
        LinearAlgebra.ldiv!(x, y)
        return y
    end
    return x \ y
end

function backslash(x::AbstractArray{<:Number,3}, y::AbstractMatrix{<:Number})
    return map(x, y) do xᵢ, yᵢ
        return xᵢ \ yᵢ # TODO: use QR with column pivoting
        # fact = LinearAlgebra.lu(xᵢ; check=false)
        # if LinearAlgebra.issuccess(fact)
        #     return LinearAlgebra.ldiv!(fact, yᵢ)
        # else
        #     @warn "LU factorization failed, falling back to QR with column pivoting."
        #     return LinearAlgebra.qr(xᵢ, LinearAlgebra.ColumnNorm()) \ yᵢ
        # end
    end
end

end
