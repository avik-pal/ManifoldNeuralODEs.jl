module ManifoldNeuralODEs

using ConcreteStructs, FastClosures
using Lux, LuxLib
using ChainRulesCore, Tracker, Zygote

const CRC = ChainRulesCore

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

export stateless_apply_with_zygote_grad

end
