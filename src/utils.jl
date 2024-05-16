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

Tracker.@grad_from_chainrules LinearAlgebra.pinv(::Tracker.TrackedMatrix)

function batched_pinv(A::AbstractArray{T, 3}) where {T}
    return mapfoldl(_expandlast1 ∘ LinearAlgebra.pinv,
        (x, y) -> cat(x, y; dims=Val(3)), eachslice(A; dims=3))
end

@inline _expand1(x::AbstractArray) = reshape(x, 1, size(x)...)
@inline _expandlast1(x::AbstractArray) = reshape(x, size(x)..., 1)

function batched_cholesky!!(A::AbstractArray{T, 3}) where {T}
    return cholesky!.(eachslice(A; dims=3))
end

function batched_cholesky!!(A::Tracker.TrackedArray{T, 3}) where {T}
    return LinearAlgebra.cholesky.(eachslice(A; dims=3))
end

function batched_ldiv!!(x::Vector, y::AbstractMatrix)
    return mapfoldl(_expandlast1 ∘ __ldiv!, hcat, zip(x, eachcol(y)))
end

function batched_ldiv!!(x::Vector, y::Tracker.TrackedMatrix)
    return mapfoldl(_expandlast1 ∘ __backslash, hcat, zip(x, eachcol(y)))
end

@inline __ldiv!(x, y) = ldiv!(x, y)
@inline __ldiv!((x, y)) = ldiv!(x, y)

@inline __backslash(x, y) = x \ y
@inline __backslash((x, y)) = x \ y

function batched_backslash(A::AbstractArray{T, 3}, b::AbstractArray{T, 2}) where {T}
    return mapfoldl(_expandlast1 ∘ __backslash, hcat, zip(eachslice(A; dims=3), eachcol(b)))
end
