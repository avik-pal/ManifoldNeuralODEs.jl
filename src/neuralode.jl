# function _update_tspan_saveat(model, tspan, saveat)
#     model = @set model.tspan = tspan
#     return @set model.kwargs = merge(NamedTuple(model.kwargs), (; saveat=saveat))
# end

# Vanilla Neural ODE
function NeuralODE(
        model, tspan, solver; augment_dim=nothing, dispatch=:NeuralODE, kwargs...)
    return @compact(; model, tspan, augment_dim, solver, dispatch, kwargs...) do x, ps
        dudt = @closure (u, p, t) -> model(ArrayAndTime(u, t), p).array

        N = ndims(x)
        u0 = augment_dim === nothing ? x :
             cat(x, zeros_like(x, augment_dim..., size(x, N)); dims=Val(N - 1))

        return solve(ODEProblem(ODEFunction{false}(dudt), u0, tspan, ps.model), solver;
            sensealg=InterpolatingAdjoint(; autojacvec=ZygoteVJP()), kwargs...)
    end
end

# # Hamiltonian Neural ODE
function NeuralHamiltonianODE(model, tspan, args...; gradient_ad=AutoZygote(), kwargs...)
    model isa HamiltonianNN || (model = HamiltonianNN(model, gradient_ad))
    return NeuralODE(model, tspan, args...; dispatch=:NeuralHamiltonianODE, kwargs...)
end

# Stabilized Neural ODE
function StabilizedNeuralODE(model, g::G, γ, tspan, solver; augment_dim=nothing,
        jacobian_ad=AutoForwardDiff(), manifold_jacobian=nothing, kwargs...) where {G}
    return @compact(; model, g, γ, tspan, jacobian_ad, manifold_jacobian, augment_dim,
        solver, dispatch=:StabilizedNeuralODE, kwargs...) do x, ps
        dudt = @closure (u, p, t) -> model(ArrayAndTime(u, t), p).array

        N = ndims(x)
        u0 = augment_dim === nothing ? x :
             cat(x, zeros_like(x, augment_dim..., size(x, N)); dims=Val(N - 1))

        init_g = g(u0, first(tspan))
        constraints = @closure (u, t) -> g(u, t) .- init_g

        ff = StabilizedODEFunction(ODEFunction{false}(dudt), constraints, γ;
            augment_dim, manifold_jacobian, jacobian_ad)
        prob = ODEProblem(ff, u0, tspan, ps.model)

        return solve(prob, solver;
            sensealg=InterpolatingAdjoint(; autojacvec=ZygoteVJP()), kwargs...)
    end
end

# Manifold Projected Neural ODE
function ManifoldProjectedNeuralODE(model, g::G, tspan, solver;
        projection_alg::Type{PAlg}=SingleFactorizeManifoldProjection,
        jacobian_ad=AutoForwardDiff(), manifold_jacobian=nothing,
        projection_kwargs=(;), callback=nothing,
        augment_dim=nothing, kwargs...) where {G, PAlg}
    cb_proj = @closure g -> PAlg(
        g; manifold_jacobian, save=false, jacobian_ad, projection_kwargs...)
    cb_fn = callback === nothing ? cb_proj :
            @closure g -> SciMLBase.CallbackSet(callback, cb_proj(g))
    return @compact(; model, g, tspan, augment_dim, solver, callback_fn=cb_fn,
        dispath=:ManifoldProjectedNeuralODE, kwargs...) do x, ps
        dudt = @closure (u, p, t) -> model(ArrayAndTime(u, t), p).array

        N = ndims(x)
        u0 = augment_dim === nothing ? x :
             cat(x, zeros_like(x, augment_dim..., size(x, N)); dims=Val(N - 1))

        init_g = g(u0, first(tspan))
        constraints = @closure (u, t) -> g(u, t) .- init_g

        ff = ODEFunction{false}(dudt)
        prob = ODEProblem(ff, u0, tspan, ps.model)

        return solve(prob, solver; callback=cb_fn(constraints),
            sensealg=InterpolatingAdjoint(; autojacvec=ZygoteVJP()), kwargs...)
    end
end
