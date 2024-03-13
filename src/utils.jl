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
