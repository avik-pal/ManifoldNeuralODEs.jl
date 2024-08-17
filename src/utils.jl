# Use `apply_with_zygote_grad` to compute the gradient of a function with Zygote
function stateless_apply_with_zygote_grad(m::LuxCore.AbstractExplicitLayer, x, ps)
    return LuxCore.stateless_apply(m, x, ps)
end

## NOTE: We need to ensure that `x` is tracked for us to hit this dispatch
function stateless_apply_with_zygote_grad(
        m::LuxCore.AbstractExplicitLayer, x::Tracker.TrackedArray, ps)
    return Tracker.track(stateless_apply_with_zygote_grad, m, x, ps)
end

Tracker.@grad function stateless_apply_with_zygote_grad(
        m::LuxCore.AbstractExplicitLayer, x, ps)
    y, ∇stateless_apply = Zygote.pullback(
        LuxCore.stateless_apply, m, Lux.recursive_map(Tracker.data, x),
        Lux.recursive_map(Tracker.data, ps))
    ∇stateless_apply_with_zygote_grad = @closure Δ′ -> begin
        Δ = CRC.unthunk(Δ′)
        _, ∂x, ∂ps = ∇stateless_apply(Δ)
        return Tracker.nobacksies(:apply_with_zygote_grad, (nothing, ∂x, ∂ps))
    end
    return y, ∇stateless_apply_with_zygote_grad
end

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

@concrete struct ArrayWithTime{T, N} <: AbstractArray{T, N}
    array <: AbstractArray
    time <: Real
end

ArrayWithTime(x::AbstractArray{T, N}, time) where {T, N} = ArrayWithTime{T, N}(x, time)

Functors.@functor ArrayWithTime

function LuxCore.apply(m::LuxCore.AbstractExplicitLayer, x::ArrayWithTime, ps, st)
    y, stₙ = LuxCore.apply(m, x.array, ps, st)
    return ArrayWithTime(y, x.time), stₙ
end

function stateless_apply_with_zygote_grad(
        m::LuxCore.AbstractExplicitLayer, x::ArrayWithTime{<:Tracker.TrackedArray}, ps)
    return Tracker.track(stateless_apply_with_zygote_grad, m, x, ps)
end

struct AnyWrapper
    val::Any
end

AnyWrapper() = AnyWrapper(nothing)

# Wrap the manifold function into a lux layer :P
@concrete struct ManifoldLayer <: LuxCore.AbstractExplicitLayer
    g
end

LuxCore.initialstates(::AbstractRNG, ::ManifoldLayer) = (; t=0.0f0,)

(m::ManifoldLayer)(x, _, st) = m.g(x, convert(eltype(x), st.t)), st

function split_augmented_state(x::AbstractArray{T, N}, dim::Int) where {T, N}
    D = size(x, N - 1) - dim
    x₁ = x[ntuple(Returns(Colon()), N - 2)..., 1:D, :]
    x₂ = x[ntuple(Returns(Colon()), N - 2)..., (D + 1):size(x, N - 1), :]
    return x₁, x₂
end

default_abstol(::Type{T}) where {T} = real(oneunit(T)) * (eps(real(one(T))))^(4 // 5)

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

@inline cat1(x, y) = vcat(x, y)
@inline cat2(x, y) = hcat(x, y)
for i in 3:10
    fname = Symbol("cat", i)
    @eval @inline $(fname)(x, y) = cat(x, y; dims=$(Val(i)))
end

@generated function map(f::F, X::AbstractArray{T, N}) where {F, T, N}
    cat_fn = Symbol("cat", N)
    return quote
        Xᵢ, Xᵣ = Iterators.peel(batchview(X))
        proto′ = f(Xᵢ)
        proto = reshape(proto′, size(proto′)..., 1)
        return Base.mapfoldl(f, $(cat_fn), Xᵣ; init=proto)
    end
end

batchview(x::AbstractArray{T, N}) where {T, N} = LuxOps.eachslice(x, Val(N))

pinv(x::AbstractArray{T, 3}) where {T} = map(LinearAlgebra.pinv, x)

inv(x::AbstractArray{T, 3}) where {T} = map(LinearAlgebra.inv, x)

reshape(x::AbstractArray, dims...) = Base.reshape(x, dims..., size(x, ndims(x)))

vec(x::AbstractArray) = reshape(x, :)

adjoint(x::AbstractArray{T, 3}) where {T} = NNlib.BatchedAdjoint(x)

transpose(x::AbstractArray{T, 3}) where {T} = NNlib.BatchedTranspose(x)

# TODO: Needs upstreaming to LuxLib
matmul(x, y) = LuxLib.batched_matmul(x, y)

function matmul(x::NNlib.BatchedAdjoint{<:Number, <:TrackedArray{T1, 3}},
        y::TrackedArray{T2, 3}) where {T1, T2}
    return Tracker.track(matmul, x, y)
end
function matmul(x::TrackedArray{T1, 3}, y::TrackedArray{T2, 3}) where {T1, T2}
    return Tracker.track(matmul, x, y)
end
Tracker.@grad function matmul(x, y)
    z = matmul(Tracker.data(x), Tracker.data(y))
    ∇matmul = @closure Δ -> begin
        ∂x = matmul(Tracker.data(Δ), NNlib.BatchedAdjoint(Tracker.data(y)))
        size(x, 3) == 1 && (∂x = sum(∂x; dims=3))
        ∂y = matmul(NNlib.BatchedAdjoint(Tracker.data(x)), Tracker.data(Δ))
        size(y, 3) == 1 && (∂y = sum(∂y; dims=3))
        return Tracker.nobacksies(:matmul, (∂x, ∂y))
    end
    return z, ∇matmul
end

Tracker.data(x::NNlib.BatchedAdjoint) = NNlib.BatchedAdjoint(Tracker.data(parent(x)))
Tracker.data(x::NNlib.BatchedTranspose) = NNlib.BatchedTranspose(Tracker.data(parent(x)))

# TODO: Needs upstreaming to Lux
jacobian(f, ad, x) = Lux.batched_jacobian(f, ad, x)

jacobian(f, ad, x::TrackedArray) = Tracker.track(jacobian, f, ad, x)

Tracker.@grad function jacobian(f, ad, x)
    J, ∇jacobian_zyg = Zygote.pullback(jacobian, f, ad, Tracker.data(x))
    ∇jacobian = @closure Δ -> begin
        return Tracker.nobacksies(:jacobian, ∇jacobian_zyg(Tracker.data(Δ)))
    end
    return J, ∇jacobian
end

struct GenericBatchedFactorization{T}
    fact::Vector{T}
end

function cholesky!(x::AbstractArray{T, 3}) where {T}
    return GenericBatchedFactorization(Base.map(LinearAlgebra.cholesky!, batchview(x)))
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

end
