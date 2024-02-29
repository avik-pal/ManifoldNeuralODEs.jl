# Implements the adjoint for NLLS Problems. This is a really bad place to keep this code,
# but I want to play around with it for sometime before moving it upstream.
function SciMLSensitivity.automatic_sensealg_choice(
        prob::NonlinearLeastSquaresProblem, u0, p, verbose)
    if isinplace(prob)
        return NLLSForwardSensitivity()
    else
        # FIXME: Update to the proper algorithm
        return NLLSForwardSensitivity()
    end
end

function _concrete_solve_adjoint(prob::NonlinearLeastSquaresProblem, alg, sensealg::Nothing,
        u0, p, originator::ADOriginator, args...; kwargs...)
    sensealg = SciMLSensitivity.automatic_sensealg_choice(prob, u0, p, false)
    return _concrete_solve_adjoint(
        prob, alg, sensealg, u0, p, originator, args...; kwargs...)
end

# Uses Forwarddiff to compute the Jacobian and then does a VJP. This is a horrible
# algorithm to use and exists for debugging purposes only.
@concrete struct NLLSForwardSensitivity <:
                 AbstractAdjointSensitivityAlgorithm{0, true, nothing} end

function _concrete_solve_adjoint(
        prob::NonlinearLeastSquaresProblem, alg, sensealg::NLLSForwardSensitivity,
        u0, p, originator::ADOriginator, args...; kwargs...)
    was_scalar = false
    if p isa Number # See https://github.com/SciML/DiffEqBase.jl/issues/1013
        was_scalar = true
        p = [p]
    end

    _prob = remake(prob; u0, p)
    sol = solve(_prob, alg, args...; kwargs...)
    proj = ProjectTo(p)

    function ∇nlls_forward_sensitivity(Δ)
        J = ForwardDiff.jacobian(p) do p_
            solve(remake(prob; u0, p=p_), alg).u
        end
        ∂p = proj(vec(Δ' * J))
        was_scalar && (∂p = ∂p[1])
        if originator isa TrackerOriginator || originator isa ReverseDiffOriginator
            return (NoTangent(), NoTangent(), NoTangent(), ∂p, NoTangent(),
                ntuple(_ -> NoTangent(), length(args))...)
        end
        return (NoTangent(), NoTangent(), NoTangent(), NoTangent(), ∂p,
            NoTangent(), ntuple(_ -> NoTangent(), length(args))...)
    end

    return sol, ∇nlls_forward_sensitivity
end

# @concrete struct ImplicitFunctionAdjoint <:
#                  AbstractAdjointSensitivityAlgorithm{0, true, nothing}
#     autojacvec
#     linsolve
#     linsolve_kwargs
# end

# Base.@pure function ImplicitFunctionAdjoint(; autojacvec = nothing, linsolve = nothing,
#         linsolve_kwargs = (;))
#     return ImplicitFunctionAdjoint(autojacvec, linsolve, linsolve_kwargs)
# end

# # Assume `f` is a OOP function with signature `f(u, p)`. Solves for `f(u, p) = 0`
# function ImplicitFunctionAdjointProblem(f::F, u, p; dgdu::DG1=nothing, dgdp::DG2=nothing,
#         g::G=nothing, kwargs...) where {F, DG1, DG2, G}
#     if dgdu === nothing && dgdp === nothing && g === nothing
#         error("Either `dgdu`, `dgdp`, or `g` must be specified.")
#     end

#     p === DiffEqBase.NullParameters() &&
#         error("Your model does not have parameters, and thus it is impossible to calculate \
#                the derivative of the solution with respect to the parameters. Your model \
#                must have parameters to use parameter sensitivity calculations!")

#     needs_concrete_jac = ifelse(SciMLBase.has_adjoint(f), false,
#         ifelse(linsolve === nothing, length(u) ≤ 50, __needs_concrete_A(linsolve)))

#     1

#     return
# end
