# The contents of this file will eventually be upstreamed into `Lux.jl`
# Internal Implementation Details
@views function __batched_forwarddiff_value_and_jacobian_chunk(
        idx::Int, ::Val{chunksize}, ::Type{Tag}, ::Type{Dual}, ::Type{Partials},
        f::F, u::AbstractMatrix{T}) where {chunksize, Tag, Dual, Partials, F, T}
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

@views function __forwarddiff_value_and_jacobian_chunk(
        idx::Int, ::Val{chunksize}, ::Type{Tag}, ::Type{Dual}, ::Type{Partials},
        f::F, u_::AbstractArray{T}) where {chunksize, Tag, Dual, Partials, F, T}
    u = vec(u_)
    L = length(u)
    idxs = idx:min(idx + chunksize - 1, L)
    idxs_prev = 1:(idx - 1)
    idxs_next = (idx + chunksize):L

    partials = map(
        𝒾 -> Partials(ntuple(𝒿 -> ifelse(𝒾 == 𝒿, oneunit(T), zero(T)), chunksize)),
        1:length(idxs))
    u_part_duals = Dual.(u[idxs], partials)

    if length(idxs_prev) == 0
        u_part_prev = similar(u_part_duals, 0)
    else
        u_part_prev = Dual.(u[idxs_prev],
            Partials.(map(𝒾 -> ntuple(_ -> zero(T), chunksize), 1:length(idxs_prev))))
    end

    if length(idxs_next) == 0
        u_part_next = similar(u_part_duals, 0)
    else
        u_part_next = Dual.(u[idxs_next],
            Partials.(map(𝒾 -> ntuple(_ -> zero(T), chunksize), 1:length(idxs_next))))
    end

    u_duals = vcat(u_part_prev, u_part_duals, u_part_next)
    y_duals = f(u_duals)

    J_partial = mapreduce(hcat, 1:chunksize) do i
        reshape(ForwardDiff.partials.(y_duals, i), :, 1)
    end

    return ForwardDiff.value.(y_duals), J_partial
end

@generated function __batched_value_and_jacobian(
        ad::AutoForwardDiff{CK}, f::F, u::AbstractMatrix{T}) where {CK, F, T}
    if CK === nothing || CK ≤ 0
        if __assert_type(u) && Base.issingletontype(F)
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

@generated function __value_and_jacobian(ad::AutoForwardDiff{CK}, f::F, p) where {CK, F}
    if CK === nothing || CK ≤ 0
        return quote
            ck = Val(batched_pickchunksize(reshape(p, :, 1)))
            return __value_and_jacobian(ad, f, p, ck)
        end
    end
    return quote
        return __value_and_jacobian(ad, f, p, $(Val(CK)))
    end
end

function __batched_value_and_jacobian(ad::AutoForwardDiff, f::F, u::AbstractMatrix{T},
        ck::Val{chunksize}) where {F, T, chunksize}
    N, B = size(u)

    nchunks, remainder = divrem(N, chunksize)

    # Cannot use the jacobian functions from ForwardDiff since they are mutating
    Tag = ad.tag === nothing ? typeof(ForwardDiff.Tag(f, T)) : typeof(ad.tag)
    Dual = ForwardDiff.Dual{Tag, T, chunksize}
    Partials = ForwardDiff.Partials{chunksize, T}

    y, J_first = __batched_forwarddiff_value_and_jacobian_chunk(
        1, ck, Tag, Dual, Partials, f, u)
    if nchunks == 1
        remainder == 0 && return y, J_first
        J = similar(J_first, size(y, 1), N, B)
        J[:, 1:chunksize, :] .= J_first
    else
        J = similar(J_first, size(y, 1), N, B)
        J[:, 1:chunksize, :] .= J_first
        for i in 2:nchunks
            J[:, ((i - 1) * chunksize + 1):(i * chunksize), :] .= last(__batched_forwarddiff_value_and_jacobian_chunk(
                (i - 1) * chunksize + 1, ck, Tag, Dual, Partials, f, u))
        end
    end

    if remainder > 0
        Dual_rem = ForwardDiff.Dual{Tag, T, remainder}
        Partials_rem = ForwardDiff.Partials{remainder, T}
        _, J_last = __batched_forwarddiff_value_and_jacobian_chunk(
            nchunks * chunksize + 1, Val(remainder), Tag, Dual_rem, Partials_rem, f, u)
        J[:, (nchunks * chunksize + 1):end, :] .= J_last
        return y, J
    end

    return y, J
end

function __value_and_jacobian(
        ad::AutoForwardDiff, f::F, p, ck::Val{chunksize}) where {F, chunksize}
    L = length(p)

    nchunks, remainder = divrem(L, chunksize)

    Tag = ad.tag === nothing ? typeof(ForwardDiff.Tag(f, eltype(p))) : typeof(ad.tag)
    Dual = ForwardDiff.Dual{Tag, eltype(p), chunksize}
    Partials = ForwardDiff.Partials{chunksize, eltype(p)}

    y, J_first = __forwarddiff_value_and_jacobian_chunk(1, ck, Tag, Dual, Partials, f, p)
    if nchunks == 1
        remainder == 0 && return y, J_first
        J = similar(J_first, size(y, 1), N, B)
        J[:, 1:chunksize, :] .= J_first
    else
        J = similar(J_first, length(y), L)
        J[:, 1:chunksize] .= J_first
        for i in 2:nchunks
            J[:, ((i - 1) * chunksize + 1):(i * chunksize)] .= last(__forwarddiff_value_and_jacobian_chunk(
                (i - 1) * chunksize + 1, ck, Tag, Dual, Partials, f, p))
        end
    end

    if remainder > 0
        Dual_rem = ForwardDiff.Dual{Tag, eltype(p), remainder}
        Partials_rem = ForwardDiff.Partials{remainder, eltype(p)}
        _, J_last = __forwarddiff_value_and_jacobian_chunk(
            nchunks * chunksize + 1, Val(remainder), Tag, Dual_rem, Partials_rem, f, p)
        J[:, (nchunks * chunksize + 1):end] .= J_last
        return y, J
    end

    return y, J
end

# Exposed API
function batched_jacobian(ad::AutoForwardDiff, f::F, u::AbstractVector{T}, p) where {F, T}
    tag = ad.tag === nothing ? ForwardDiff.Tag{ManifoldNeuralODEsTag, eltype(u)}() : ad.tag
    _f = Base.Fix2(f, p)
    cfg = ForwardDiff.JacobianConfig(_f, u, ForwardDiff.Chunk{get_chunksize(ad, u)}(), tag)
    J = ForwardDiff.jacobian(_f, u, cfg)
    (__assert_type(u) && Base.issingletontype(F)) && return J::parameterless_type(u){T, 2}
    return J
end

function batched_jacobian(ad::AutoForwardDiff, f::F, u::AbstractArray, p) where {F}
    B = size(u, ndims(u))
    f_mat = @closure (x, p) -> reshape(f(reshape(x, size(u)), p), :, B)
    return batched_jacobian(ad, f_mat, reshape(u, :, B), p)
end

function batched_jacobian(ad::AutoForwardDiff, f::F, u::AbstractMatrix, p) where {F}
    return last(__batched_value_and_jacobian(ad, Base.Fix2(f, p), u))
end

jacobian(ad::AutoForwardDiff, f::F, p) where {F} = last(__value_and_jacobian(ad, f, p))

# Differentiate the Jacobian
function rrule(::RuleConfig{>:HasReverseMode}, ::typeof(batched_jacobian),
        ad::AutoForwardDiff, f::F, x::AbstractMatrix, ::Nothing) where {F}  # Shortcut for no parameters
    N, B = size(x)
    J, H = __batched_value_and_jacobian(
        ad, @closure(y->reshape(batched_jacobian(ad, f, y, p), :, B)), x)

    function ∇batched_forward_jacobian(Δ)
        ∂x = reshape(batched_mul(reshape(Δ, 1, :, B), H), N, B)
        return NoTangent(), NoTangent(), NoTangent(), ∂x, NoTangent()
    end

    return reshape(J, :, N, B), ∇batched_forward_jacobian
end

function rrule(::RuleConfig{>:HasReverseMode}, ::typeof(batched_jacobian),
        ad::AutoForwardDiff, f::F, x::AbstractMatrix, p) where {F}
    N, B = size(x)
    J, H = __batched_value_and_jacobian(
        ad, @closure(y->reshape(batched_jacobian(ad, f, y, p), :, B)), x)

    fₚ = @closure p -> batched_jacobian(ad, f, x, p)
    Jₚ = jacobian(ad, fₚ, p)  # This is not the best implementation out there but it works for now

    function ∇batched_forward_jacobian(Δ)
        ∂x = reshape(batched_mul(reshape(Δ, 1, :, B), H), N, B)
        ∂p = reshape(reshape(Δ, 1, :) * Jₚ, size(p))
        return NoTangent(), NoTangent(), NoTangent(), ∂x, ∂p
    end

    return reshape(J, :, N, B), ∇batched_forward_jacobian
end
