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
    _prob = remake(prob; u0, p)
    sol = solve(_prob, alg, args...; kwargs...)
    proj = ProjectTo(p)

    function ∇nlls_forward_sensitivity(Δ)
        J = ForwardDiff.jacobian(p) do p_
            solve(remake(prob; u0, p=p_), alg).u
        end
        ∂p = proj(vec(Δ' * J))
        if originator isa TrackerOriginator || originator isa ReverseDiffOriginator
            return (NoTangent(), NoTangent(), NoTangent(), ∂p, NoTangent(),
                ntuple(_ -> NoTangent(), length(args))...)
        end
        return (NoTangent(), NoTangent(), NoTangent(), NoTangent(), ∂p,
            NoTangent(), ntuple(_ -> NoTangent(), length(args))...)
    end

    return sol, ∇nlls_forward_sensitivity
end

# @concrete struct NLLSImplicitAdjoint <:
#                  AbstractAdjointSensitivityAlgorithm{0, true, nothing}
#     autojacvec
#     linsolve
#     linsolve_kwargs
# end

# Base.@pure function NLLSImplicitAdjoint(; autojacvec = nothing, linsolve = nothing,
#         linsolve_kwargs = (;))
#     return SteadyStateAdjoint{chunk_size, autodiff, diff_type, typeof(autojacvec),
#         typeof(linsolve), typeof(linsolve_kwargs)}(autojacvec, linsolve, linsolve_kwargs)
# end
