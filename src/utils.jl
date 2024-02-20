@inline _unwrap_val(::Val{x}) where {x} = x
@inline _unwrap_val(x) = x

# Batched Forward Diff Jacobian Computation
struct ManifoldNeuralODEsTag end

function ForwardDiff.checktag(::Type{<:ForwardDiff.Tag{<:ManifoldNeuralODEsTag, <:T}},
        f::F, x::AbstractArray{T}) where {T, F}
    return true
end

function __get_value_and_jacobian_chunk(
        idx::Int, ::Val{chunksize}, ::Type{Dual}, ::Type{Partials}, f::F,
        u::AbstractMatrix{T}) where {chunksize, Dual, Partials, F, T}
    N, B = size(u)
    idxs = idx:min(idx + chunksize - 1, N)
    idxs_prev = 1:(idx - 1)
    idxs_next = (idx + chunksize):N

    partials = map(
        𝒾 -> Partials(ntuple(𝒿 -> ifelse(𝒾 == 𝒿, oneunit(T), zero(T)), chunksize)),
        1:length(idxs))
    u_part_duals = Dual.(u[idxs, :], partials)

    if length(idxs_prev) == 0
        u_part_prev = similar(u_part_duals, 0, B)
    else
        u_part_prev = Dual.(u[idxs_prev, :],
            Partials.(map(𝒾 -> ntuple(_ -> zero(T), chunksize), 1:length(idxs_prev))))
    end

    if length(idxs_next) == 0
        u_part_next = similar(u_part_duals, 0, B)
    else
        u_part_next = Dual.(u[idxs_next, :],
            Partials.(map(𝒾 -> ntuple(_ -> zero(T), chunksize), 1:length(idxs_next))))
    end

    u_duals = vcat(u_part_prev, u_part_duals, u_part_next)
    y_duals = f(u_duals)

    J_partial = mapreduce(hcat, 1:chunksize) do i
        reshape(ForwardDiff.partials.(y_duals, i), :, 1, B)
    end

    return ForwardDiff.value.(y_duals), J_partial
end

# Force Type Stability, this will fail if the return type doesn't match the input type
function batched_value_and_jacobian(f::F, u::AbstractMatrix{T}) where {F, T}
    rType = Tuple{typeof(u), ArrayInterface.parameterless_type(u){T, 3}}
    return batched_value_and_jacobian(
        f, u, Val(ForwardDiff.pickchunksize(size(u, 1))))::rType
end

function batched_value_and_jacobian(
        f::F, u::AbstractMatrix{T}, ck::Val{chunksize}) where {F, T, chunksize}
    N, B = size(u)

    nchunks, remainder = divrem(N, chunksize)

    # Cannot use the jacobian functions from ForwardDiff since they are mutating
    Dual = ForwardDiff.Dual{ForwardDiff.Tag{ManifoldNeuralODEsTag, T}, T, chunksize}
    Partials = ForwardDiff.Partials{chunksize, T}

    __value_and_jacobian_fn = @closure i -> __get_value_and_jacobian_chunk(
        (i - 1) * chunksize + 1, ck, Dual, Partials, f, u)

    y, J_first = __get_value_and_jacobian_chunk(1, ck, Dual, Partials, f, u)
    J = mapreduce(last ∘ __value_and_jacobian_fn, hcat, 2:nchunks; init=J_first)

    if remainder > 0
        Dual_rem = ForwardDiff.Dual{ForwardDiff.Tag{ManifoldNeuralODEsTag, T}, T, remainder}
        Partials_rem = ForwardDiff.Partials{remainder, T}
        _, J_last = __get_value_and_jacobian_chunk(
            nchunks * chunksize + 1, Val(remainder), Dual_rem, Partials_rem, f, u)
        JJ = J_last::typeof(J)
        return y, hcat(J, JJ)
    end

    return y, J
end

batched_forwarddiff_jacobian(f::F, u::AbstractVector) where {F} = ForwardDiff.jacobian(f, u)

function batched_forwarddiff_jacobian(f::F, u::AbstractArray) where {F}
    B = size(u, ndims(u))
    f_ = @closure x -> reshape(f(reshape(x, size(u))), :, B)
    _, J = batched_forwarddiff_jacobian(f_, reshape(u, :, B))
    return J
end

function batched_forwarddiff_jacobian(f::F, u::AbstractMatrix) where {F}
    return last(batched_value_and_jacobian(f, u))
end

function CRC.rrule(
        ::typeof(batched_forwarddiff_jacobian), f::F, x::AbstractMatrix) where {F}
    N, B = size(x)
    J, H = batched_value_and_jacobian(
        @closure(y->reshape(batched_forwarddiff_jacobian(f, y), :, B)), x)

    function ∇batched_forward_jacobian(Δ)
        ∂x = reshape(batched_mul(reshape(Δ, 1, :, B), H), N, B)
        return NoTangent(), NoTangent(), ∂x
    end

    return J, ∇batched_forward_jacobian
end

# Batched `pinv`
@inline batched_pinv(x::AbstractMatrix{T}) where {T} = pinv(x)
function batched_pinv(x::AbstractArray{T, 3}) where {T}
    N1, N2, _ = size(x)
    return mapreduce(pinv, (x, y) -> cat(x, y; dims=Val(3)),
        Lux._eachslice(x, Val(3)); init=similar(x, N1, N2, 0))
end

# Batched Matrix Multiply: Shadow the operator from NNlib.jl
@inline ⊠(A::AbstractMatrix{T1}, B::AbstractMatrix{T2}) where {T1, T2} = A * B
@inline ⊠(A::AbstractArray{T1, 3}, B::AbstractArray{T2, 3}) where {T1, T2} = batched_mul(
    A, B)

# Batched Transpose
@inline batched_T(x::AbstractMatrix) = transpose(x)
@inline batched_T(x::AbstractArray) = batched_transpose(x)
