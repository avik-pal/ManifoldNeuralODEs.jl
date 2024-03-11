# @inline _unwrap_val(::Val{x}) where {x} = x
# @inline _unwrap_val(x) = x

# # Batched `pinv`
# @inline batched_pinv(x::AbstractMatrix{T}) where {T} = pinv(x)
# function batched_pinv(x::AbstractArray{T, 3}) where {T}
#     N1, N2, _ = size(x)
#     return mapreduce(pinv, (x, y) -> cat(x, y; dims=Val(3)),
#         _eachslice(x, Val(3)); init=similar(x, N1, N2, 0))
# end

# # Batched Matrix Multiply: Shadow the operator from NNlib.jl
# @inline ⊠(A::AbstractMatrix{T1}, B::AbstractMatrix{T2}) where {T1, T2} = A * B
# @inline ⊠(A::AbstractArray{T1, 3}, B::AbstractArray{T2, 3}) where {T1, T2} = batched_mul(
#     A, B)

# # Batched Transpose
# @inline batched_T(x::AbstractMatrix) = transpose(x)
# @inline batched_T(x::AbstractArray) = batched_transpose(x)

# # chunksize
# @inline batched_pickchunksize(x::AbstractVector) = batched_pickchunksize(length(x))
# @inline batched_pickchunksize(x::AbstractMatrix) = batched_pickchunksize(size(x, 1))
# @inline batched_pickchunksize(x::AbstractArray) = batched_pickchunksize(reshape(
#     x, :, size(x, ndims(x))))
# @inline batched_pickchunksize(N::Int) = min(N, 8)

# # ForwardDiff helpers
# @generated function get_chunksize(::AutoForwardDiff{CK}, u::AbstractArray) where {CK}
#     (CK === nothing || CK ≤ 0) && return :(batched_pickchunksize(u))
#     return :(CK)
# end

# # Assert Type
# Base.@assume_effects :total __assert_type(x)=true
# Base.@assume_effects :total __assert_type(::Type{<:AbstractArray{<:ForwardDiff.Dual}})=false
# Base.@assume_effects :total __assert_type(::Type{<:ReverseDiff.TrackedArray})=false
# Base.@assume_effects :total __assert_type(::Type{<:AbstractArray{<:ReverseDiff.TrackedReal}})=false

# @inline __needs_concrete_A(l) = LinearSolve.needs_concrete_A(l)
# @inline __needs_concrete_A(::Nothing) = false

# MLUtils.jl has too many unwanted dependencies
@inline fill_like(x::AbstractArray, v, ::Type{T}, dims...) where {T} = fill!(
    similar(x, T, dims...), v)
@inline fill_like(x::AbstractArray, v, dims...) = fill_like(x, v, eltype(x), dims...)

@inline zeros_like(x::AbstractArray, ::Type{T}, dims...) where {T} = fill_like(
    x, zero(T), T, dims...)
@inline zeros_like(x::AbstractArray, dims...) = zeros_like(x, eltype(x), dims...)

@inline ones_like(x::AbstractArray, ::Type{T}, dims...) where {T} = fill_like(
    x, one(T), T, dims...)
@inline ones_like(x::AbstractArray, dims...) = ones_like(x, eltype(x), dims...)

CRC.@non_differentiable fill_like(::Any...)
CRC.@non_differentiable zeros_like(::Any...)
CRC.@non_differentiable ones_like(::Any...)

# Split the augmented dimension
@inline function _split_augmented_state(
        X::AbstractArray{T, N}, dim::Int; copy::Val{C}=Val(false)) where {T, N, C}
    D = size(X, N - 1) - dim
    X_main = selectdim(X, N - 1, 1:D)
    X_aug = selectdim(X, N - 1, (D + 1):size(X, N - 1))
    C && return Base.copy(X_main), Base.copy(X_aug)  # Make them contiguous
    return X_main, X_aug
end
