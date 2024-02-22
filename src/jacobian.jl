# The contents of this file will eventually be upstreamed into `Lux.jl`
# Internal Implementation Details
struct ManifoldNeuralODEsTag end

function ForwardDiff.checktag(::Type{<:ForwardDiff.Tag{<:ManifoldNeuralODEsTag, <:T}},
        f::F, x::AbstractArray{T}) where {T, F}
    return true
end

function __forwarddiff_value_and_jacobian_chunk(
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

@generated function __batched_value_and_jacobian(
        ad::AutoForwardDiff{CK}, f::F, u::AbstractMatrix{T}) where {CK, F, T}
    if CK === nothing || CK ≤ 0
        if __assert_type(u)
            rType = Tuple{u, parameterless_type(u){T, 3}}
            return quote
                ck = Val(batched_pickchunksize(u))
                return __batched_value_and_jacobian(ad, f, u, ck)::$(rType)
            end
        else # Cases like ReverseDiff over ForwardDiff
            return quote
                ck = Val(batched_pickchunksize(u))
                return __batched_value_and_jacobian(ad, f, u, ck)
            end
        end
    end
    return quote
        return __batched_value_and_jacobian(ad, f, u, $(Val(CK)))
    end
end

function __batched_value_and_jacobian(ad::AutoForwardDiff, f::F, u::AbstractMatrix{T},
        ck::Val{chunksize}) where {F, T, chunksize}
    N, B = size(u)

    nchunks, remainder = divrem(N, chunksize)

    # Cannot use the jacobian functions from ForwardDiff since they are mutating
    Tag = ad.tag === nothing ? ForwardDiff.Tag{ManifoldNeuralODEsTag, T} : typeof(ad.tag)
    Dual = ForwardDiff.Dual{Tag, T, chunksize}
    Partials = ForwardDiff.Partials{chunksize, T}

    y, J_first = __forwarddiff_value_and_jacobian_chunk(1, ck, Dual, Partials, f, u)
    if nchunks == 1
        J = J_first
    else
        Js = Vector{typeof(J_first)}(undef, nchunks - 1)
        for i in 2:nchunks
            Js[i - 1] = last(__forwarddiff_value_and_jacobian_chunk(
                (i - 1) * chunksize + 1, ck, Dual, Partials, f, u))
        end
        J = hcat(J_first, reduce(hcat, Js))
    end

    if remainder > 0
        Dual_rem = ForwardDiff.Dual{Tag, T, remainder}
        Partials_rem = ForwardDiff.Partials{remainder, T}
        _, J_last = __forwarddiff_value_and_jacobian_chunk(
            nchunks * chunksize + 1, Val(remainder), Dual_rem, Partials_rem, f, u)
        JJ = J_last::typeof(J_first)
        return y, hcat(J, JJ)
    end

    return y, J
end

# Exposed API
function batched_jacobian(ad::AutoForwardDiff, f::F, u::AbstractVector{T}) where {F, T}
    tag = ad.tag === nothing ? ForwardDiff.Tag{ManifoldNeuralODEsTag, eltype(u)}() : ad.tag
    cfg = ForwardDiff.JacobianConfig(f, u, ForwardDiff.Chunk{get_chunksize(ad, u)}(), tag)
    return ForwardDiff.jacobian(f, u, cfg)::parameterless_type(u){T, 2}
end

function batched_jacobian(ad::AutoForwardDiff, f::F, u::AbstractArray) where {F}
    B = size(u, ndims(u))
    f_mat = @closure x -> reshape(f(reshape(x, size(u))), :, B)
    return batched_jacobian(ad, f_mat, reshape(u, :, B))
end

function batched_jacobian(ad::AutoForwardDiff, f::F, u::AbstractMatrix) where {F}
    return last(__batched_value_and_jacobian(ad, f, u))
end

function rrule(
        ::typeof(batched_jacobian), ad::AutoForwardDiff, f::F, x::AbstractMatrix) where {F}
    N, B = size(x)
    J, H = __batched_value_and_jacobian(
        ad, @closure(y->reshape(batched_jacobian(ad, f, y), :, B)), x)

    function ∇batched_forward_jacobian(Δ)
        ∂x = reshape(batched_mul(reshape(Δ, 1, :, B), H), N, B)
        return NoTangent(), NoTangent(), NoTangent(), ∂x
    end

    return J, ∇batched_forward_jacobian
end
