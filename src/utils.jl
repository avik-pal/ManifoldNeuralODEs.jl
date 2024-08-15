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

@concrete struct ArrayAndTime
    array <: AbstractArray
    time <: Real
end

Functors.@functor ArrayAndTime

function LuxCore.apply(m::LuxCore.AbstractExplicitLayer, x::ArrayAndTime, ps, st)
    y, stₙ = LuxCore.apply(m, x.array, ps, st)
    return ArrayAndTime(y, x.time), stₙ
end

function stateless_apply_with_zygote_grad(
        m::LuxCore.AbstractExplicitLayer, x::ArrayAndTime{<:Tracker.TrackedArray}, ps)
    return Tracker.track(stateless_apply_with_zygote_grad, m, x, ps)
end

struct AnyWrapper
    val::Any
end
