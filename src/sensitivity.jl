struct ManifoldGradientFreeAdjoint{S <: AbstractAdjointSensitivityAlgorithm, CS, AD, FDT} <:
       AbstractAdjointSensitivityAlgorithm{CS, AD, FDT}
    sensealg::S

    function ManifoldGradientFreeAdjoint(sensealg::AbstractAdjointSensitivityAlgorithm{
            CS, AD, FDT}=InterpolatingAdjoint()) where {CS, AD, FDT}
        sensealg isa ManifoldGradientFreeAdjoint && return sensealg
        return new{typeof(sensealg), CS, AD, FDT}(sensealg)
    end
end

function SciMLSensitivity.setvjp(alg::ManifoldGradientFreeAdjoint, vjp)
    return ManifoldGradientFreeAdjoint(SciMLSensitivity.setvjp(alg.sensealg, vjp))
end

# No Tracking for No Parameter Manifolds
# function SciMLSensitivity.TrackedAffect(
#         t::Number, u, p, affect!::AbstractManifoldProjectionAlgorithm{true}, correction)
#     return affect!
# end

const TrackedManifoldProjectionAffect = SciMLSensitivity.TrackedAffect{
    T, T2, T3, <:AbstractManifoldProjectionAlgorithm{true}} where {T, T2, T3}

# function SciMLSensitivity._setup_reverse_callbacks(
#         cb::DiscreteCallback, affect::TrackedManifoldProjectionAffect,
#         sensealg, dgdu, dgdp, loss_ref, terminated)
#     @assert sensealg.autojacvec isa SciMLSensitivity.ZygoteVJP

#     dgdp !== nothing &&
#         error("We have not yet implemented custom adjoint rules to support parameter-dependent loss functions for hybrid systems.")

#     # ReverseLossCallback adds gradients before and after the callback if save_positions is (true, true).
#     # This, however, means that we must check the save_positions setting within the callback.
#     # if save_positions = [1,1] is true the loss gradient is accumulated correctly before and after callback.
#     # if save_positions = [0,0] no extra gradient is added.
#     # if save_positions = [0,1] the gradient contribution is added before the callback but no additional gradient is added afterwards.
#     # if save_positions = [1,0] the gradient contribution is added before, and in principle we would need to correct the adjoint state again. Therefore,

#     cb.save_positions == [1, 0] && error("save_positions=[1,0] is currently not supported.")

#     # event times
#     times = cb.affect!.event_times

#     # precompute w and wp to generate a tape
#     # cb_diffcaches = get_cb_diffcaches(cb, sensealg.autojacvec)

#     function affect!(integrator)
#         indx, pos_neg = SciMLSensitivity.get_indx(cb, integrator.t)
#         tprev = get_tprev(cb, indx, pos_neg)
#         event_idx = nothing

        # update diffcache here to use the correct precompiled callback tape
        #     w, wp = setup_w_wp(cb, sensealg.autojacvec, pos_neg, event_idx, tprev)
        #     diffcaches = cb_diffcaches[pos_neg, event_idx]

        #     S = integrator.f.f # get the sensitivity function

        #     # Create a fake sensitivity function to do the vjps
        #     fakeS = CallbackSensitivityFunction(w, sensealg, diffcaches[1], integrator.sol.prob)

        #     du = first(get_tmp_cache(integrator))
        #     λ, grad, y, dλ, dgrad, dy = split_states(du, integrator.u, integrator.t, S)

        #     # if save_positions[2] = false, then the right limit is not saved. Thus, for
        #     # the QuadratureAdjoint we would need to lift y from the left to the right limit.
        #     # However, one also needs to update dgrad later on.
        #     if (sensealg isa QuadratureAdjoint && !cb.save_positions[2]) ||
        #        (sensealg isa InterpolatingAdjoint && ischeckpointing(sensealg))
        #         w(y, y, integrator.p, integrator.t)
        #     end

        #     if cb isa Union{ContinuousCallback, VectorContinuousCallback}
        #         # correction of the loss function sensitivity for continuous callbacks
        #         # wrt dependence of event time t on parameters and initial state.
        #         # Must be handled here because otherwise it is unclear if continuous or
        #         # discrete callback was triggered.
        #         @unpack correction = cb.affect!
        #         @unpack dy_right, Lu_right = correction
        #         # compute #f(xτ_right,p_right,τ(x₀,p))
        #         compute_f!(dy_right, S, y, integrator)
        #         # if callback did not terminate the time evolution, we have to compute one more correction term.
        #         if cb.save_positions[2] && !correction.terminated
        #             loss_indx = correction.cur_time[] + 1
        #             loss_correction!(Lu_right, y, integrator, dgdu, dgdp, loss_indx)
        #         else
        #             Lu_right .*= false
        #         end
        #     end

        #     update_p = copy_to_integrator!(cb, y, integrator.p, indx, pos_neg)

        #     if sensealg isa BacksolveAdjoint
        #         # reshape u and du (y and dy) to match forward pass (e.g., for matrices as initial conditions). Only needed for BacksolveAdjoint
        #         _y = S.y
        #         if eltype(y) <: ForwardDiff.Dual # handle implicit solvers
        #             copyto!(vec(_y), ForwardDiff.value.(y))
        #         else
        #             copyto!(vec(_y), y)
        #         end
        #         y = _y
        #     end

        #     if cb isa Union{ContinuousCallback, VectorContinuousCallback}
        #         # compute the correction of the right limit (with left state limit inserted into dgdt)
        #         @unpack dy_left, cur_time = correction
        #         compute_f!(dy_left, S, y, integrator)
        #         dgdt(dy_left, correction, sensealg, y, integrator, tprev, event_idx)
        #         if !correction.terminated
        #             implicit_correction!(Lu_right, dλ, λ, dy_right, correction)
        #             correction.terminated = false # additional callbacks might have happened which didn't terminate the time evolution
        #         end
        #     end

        #     if update_p
        #         # changes in parameters
        #         if !(sensealg isa QuadratureAdjoint)
        #             # reinit diffcache struct
        #             #diffcache(t2)
        #             fakeSp = CallbackSensitivityFunction(
        #                 wp, sensealg, diffcaches[2], integrator.sol.prob)
        #             #vjp with Jacobin given by dw/dp before event and vector given by grad
        #             vecjacobian!(dgrad, integrator.p, grad, y, integrator.t,
        #                 fakeSp; dgrad=nothing, dy=nothing)
        #             grad .= dgrad
        #         end
        #     end

        #     vecjacobian!(dλ, y, λ, integrator.p, integrator.t, fakeS; dgrad=dgrad, dy=dy)

        #     dgrad !== nothing && (dgrad .*= -1)
        #     if cb isa Union{ContinuousCallback, VectorContinuousCallback}
        #         # second correction to correct for left limit
        #         @unpack Lu_left = correction
        #         implicit_correction!(Lu_left, dλ, dy_left, correction)
        #         dλ .+= Lu_left - Lu_right

        #         if cb.save_positions[1] == true
        #             # if the callback saved the first position, we need to implicitly correct this value as well
        #             loss_indx = correction.cur_time[]
        #             implicit_correction!(
        #                 Lu_left, dy_left, correction, y, integrator, dgdu, dgdp, loss_indx)
        #             dλ .+= Lu_left
        #         end
        #     end

        #     λ .= dλ

        #     if !(sensealg isa QuadratureAdjoint)
        #         grad .-= dgrad
        #     end
#         error(111)
#     end

#     return PresetTimeCallback(times, affect!; save_positions=(false, false))
# end

# This is mostly a copy of DiffEqBase._concrete_solve_adjoint from SciMLSensitivity.jl
# I will upstream this function after some testing is done
# function DiffEqBase._concrete_solve_adjoint(
#         prob::ODEProblem, alg, _sensealg::ManifoldGradientFreeAdjoint, u0,
#         p, originator::SciMLBase.ADOriginator, args...; save_start=true,
#         save_end=true, saveat=eltype(prob.tspan)[], save_idxs=nothing, kwargs...)
#     sensealg = _sensealg.sensealg

#     if !(sensealg isa GaussAdjoint) &&
#        !(p isa Union{Nothing, SciMLBase.NullParameters, AbstractArray}) ||
#        (p isa AbstractArray && !Base.isconcretetype(eltype(p)))
#         throw(SciMLSensitivity.AdjointSensitivityParameterCompatibilityError())
#     end

#     # Remove saveat, etc. from kwargs since it's handled separately
#     # and letting it jump back in there can break the adjoint
#     kwargs_prob = NamedTuple(filter(
#         x -> x[1] != :saveat &&
#                  x[1] != :save_start &&
#                  x[1] != :save_end &&
#                  x[1] != :save_idxs,
#         prob.kwargs))

#     if haskey(kwargs, :callback)
#         cb = SciMLSensitivity.track_callbacks(SciMLBase.CallbackSet(kwargs[:callback]),
#             prob.tspan[1], prob.u0, prob.p, sensealg)
#         _prob = SciMLBase.remake(
#             prob; u0=u0, p=p, kwargs=merge(kwargs_prob, (; callback=cb)))
#     else
#         cb = nothing
#         _prob = SciMLBase.remake(prob; u0=u0, p=p, kwargs=kwargs_prob)
#     end

#     # Remove callbacks, saveat, etc. from kwargs since it's handled separately
#     kwargs_fwd = NamedTuple{Base.diff_names(Base._nt_names(values(kwargs)), (:callback,))}(values(kwargs))

#     # Capture the callback_adj for the reverse pass and remove both callbacks
#     kwargs_adj = NamedTuple{Base.diff_names(
#         Base._nt_names(values(kwargs)), (:callback_adj, :callback, :sensealg))}(values(kwargs))

#     isq = sensealg isa QuadratureAdjoint
#     if sensealg isa BacksolveAdjoint
#         sol = solve(_prob, alg, args...; save_noise=true, save_start=save_start,
#             save_end=save_end, saveat=saveat, kwargs_fwd...)
#     elseif SciMLSensitivity.ischeckpointing(sensealg)
#         sol = solve(_prob, alg, args...; save_noise=true, save_start=true,
#             save_end=true, saveat=saveat, kwargs_fwd...)
#     else
#         sol = solve(_prob, alg, args...; save_noise=true,
#             save_start=true, save_end=true, kwargs_fwd...)
#     end

#     # Force `save_start` and `save_end` in the forward pass This forces the
#     # solver to do the backsolve all the way back to `u0` Since the start aliases
#     # `_prob.u0`, this doesn't actually use more memory But it cleans up the
#     # implementation and makes `save_start` and `save_end` arg safe.
#     if sensealg isa BacksolveAdjoint
#         # Saving behavior unchanged
#         ts = sol.t
#         only_end = length(ts) == 1 && ts[1] == _prob.tspan[2]
#         out = DiffEqBase.sensitivity_solution(sol, sol.u, ts)
#     elseif saveat isa Number
#         if _prob.tspan[2] > _prob.tspan[1]
#             ts = _prob.tspan[1]:convert(typeof(_prob.tspan[2]), abs(saveat)):_prob.tspan[2]
#         else
#             ts = _prob.tspan[2]:convert(typeof(_prob.tspan[2]), abs(saveat)):_prob.tspan[1]
#         end
#         # if _prob.tspan[2]-_prob.tspan[1] is not a multiple of saveat, one looses the last ts value
#         sol.t[end] !== ts[end] && (ts = fix_endpoints(sensealg, sol, ts))
#         if cb === nothing
#             _out = sol(ts)
#         else
#             _, duplicate_iterator_times = separate_nonunique(sol.t)
#             _out, ts = out_and_ts(ts, duplicate_iterator_times, sol)
#         end

#         out = if save_idxs === nothing
#             out = DiffEqBase.sensitivity_solution(sol, _out.u, ts)
#         else
#             out = DiffEqBase.sensitivity_solution(
#                 sol, [_out.u[i][save_idxs] for i in 1:length(_out)], ts)
#         end
#         only_end = length(ts) == 1 && ts[1] == _prob.tspan[2]
#     elseif isempty(saveat)
#         no_start = !save_start
#         no_end = !save_end
#         sol_idxs = 1:length(sol)
#         no_start && (sol_idxs = sol_idxs[2:end])
#         no_end && (sol_idxs = sol_idxs[1:(end - 1)])
#         only_end = length(sol_idxs) <= 1
#         _u = sol.u[sol_idxs]
#         u = save_idxs === nothing ? _u : [x[save_idxs] for x in _u]
#         ts = sol.t[sol_idxs]
#         out = DiffEqBase.sensitivity_solution(sol, u, ts)
#     else
#         _saveat = saveat isa Array ? sort(saveat) : saveat # for minibatching
#         if cb === nothing
#             _saveat = eltype(_saveat) <: typeof(prob.tspan[2]) ?
#                       convert.(typeof(_prob.tspan[2]), _saveat) : _saveat
#             ts = _saveat
#             _out = sol(ts)
#         else
#             _ts, duplicate_iterator_times = SciMLSensitivity.separate_nonunique(sol.t)
#             _out, ts = SciMLSensitivity.out_and_ts(_saveat, duplicate_iterator_times, sol)
#         end

#         out = if save_idxs === nothing
#             out = DiffEqBase.sensitivity_solution(sol, _out.u, ts)
#         else
#             out = DiffEqBase.sensitivity_solution(
#                 sol, [_out.u[i][save_idxs] for i in 1:length(_out)], ts)
#         end
#         only_end = length(ts) == 1 && ts[1] == _prob.tspan[2]
#     end

#     _save_idxs = save_idxs === nothing ? Colon() : save_idxs

#     function adjoint_sensitivity_backpass(Δ)
#         function df_iip(_out, u, p, t, i)
#             outtype = _out isa SubArray ? DiffEqBase.parameterless_type(_out.parent) :
#                       DiffEqBase.parameterless_type(_out)
#             if only_end
#                 eltype(Δ) <: NoTangent && return
#                 if (Δ isa AbstractArray{<:AbstractArray} ||
#                     Δ isa SciMLBase.AbstractVectorOfArray) &&
#                    length(Δ) == 1 &&
#                    i == 1
#                     # user did sol[end] on only_end
#                     x = Δ isa SciMLBase.AbstractVectorOfArray ? Δ.u[1] : Δ[1]
#                     if _save_idxs isa Number
#                         vx = vec(x)
#                         _out[_save_idxs] .= vx[_save_idxs]
#                     elseif _save_idxs isa Colon
#                         vec(_out) .= vec(SciMLSensitivity.adapt(outtype, x))
#                     else
#                         vec(@view(_out[_save_idxs])) .= SciMLSensitivity.adapt(
#                             outtype, vec(x)[_save_idxs])
#                     end
#                 else
#                     Δ isa NoTangent && return
#                     if _save_idxs isa Number
#                         x = vec(Δ)
#                         _out[_save_idxs] .= SciMLSensitivity.adapt(
#                             outtype, @view(x[_save_idxs]))
#                     elseif _save_idxs isa Colon
#                         vec(_out) .= vec(SciMLSensitivity.adapt(outtype, Δ))
#                     else
#                         x = vec(Δ)
#                         vec(@view(_out[_save_idxs])) .= SciMLSensitivity.adapt(
#                             outtype, @view(x[_save_idxs]))
#                     end
#                 end
#             else
#                 !Base.isconcretetype(eltype(Δ)) &&
#                     (Δ[i] isa NoTangent || eltype(Δ) <: NoTangent) &&
#                     return
#                 if Δ isa AbstractArray{<:AbstractArray} ||
#                    Δ isa SciMLBase.AbstractVectorOfArray
#                     x = Δ isa SciMLBase.AbstractVectorOfArray ? Δ.u[i] : Δ[i]
#                     if _save_idxs isa Number
#                         _out[_save_idxs] = x[_save_idxs]
#                     elseif _save_idxs isa Colon
#                         vec(_out) .= vec(x)
#                     else
#                         vec(@view(_out[_save_idxs])) .= vec(@view(x[_save_idxs]))
#                     end
#                 else
#                     if _save_idxs isa Number
#                         _out[_save_idxs] = SciMLSensitivity.adapt(outtype,
#                             reshape(Δ, prod(size(Δ)[1:(end - 1)]), size(Δ)[end])[
#                                 _save_idxs, i])
#                     elseif _save_idxs isa Colon
#                         vec(_out) .= vec(SciMLSensitivity.adapt(outtype,
#                             reshape(Δ, prod(size(Δ)[1:(end - 1)]), size(Δ)[end])[:, i]))
#                     else
#                         vec(@view(_out[_save_idxs])) .= vec(SciMLSensitivity.adapt(outtype,
#                             reshape(Δ, prod(size(Δ)[1:(end - 1)]), size(Δ)[end])[:, i]))
#                     end
#                 end
#             end
#         end

#         # Remove the AbstractManifoldProjectionAlgorithm{true} from the callback
#         # NOTE: This is the main part, we filter out the necessary callbacks
#         continuous_callbacks = cb.continuous_callbacks
#         discrete_callbacks = filter(
#             x -> !(x.affect! isa AbstractManifoldProjectionAlgorithm{true}),
#             cb.discrete_callbacks)
#         cb = SciMLBase.CallbackSet(continuous_callbacks, discrete_callbacks)

#         if haskey(kwargs_adj, :callback_adj)
#             cb2 = SciMLBase.CallbackSet(cb, kwargs[:callback_adj])
#         else
#             cb2 = cb
#         end

#         du0, dp = SciMLSensitivity.adjoint_sensitivities(
#             sol, alg, args...; t=ts, dgdu_discrete=df_iip,
#             sensealg=sensealg, callback=cb2, kwargs_adj...)

#         du0 = reshape(du0, size(u0))

#         dp = p === nothing || p === DiffEqBase.NullParameters() ? nothing :
#              dp isa AbstractArray ? reshape(dp', size(p)) : dp

#         if originator isa SciMLBase.TrackerOriginator ||
#            originator isa SciMLBase.ReverseDiffOriginator
#             (NoTangent(), NoTangent(), du0, dp, NoTangent(),
#                 ntuple(_ -> NoTangent(), length(args))...)
#         else
#             (NoTangent(), NoTangent(), NoTangent(), du0, dp,
#                 NoTangent(), ntuple(_ -> NoTangent(), length(args))...)
#         end
#     end

#     return out, adjoint_sensitivity_backpass
# end
