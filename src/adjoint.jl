# Implements the adjoint for NLLS Problems. This is a really bad place to keep this code,
# but I want to play around with it for sometime before moving it upstream.
function SciMLSensitivity.automatic_sensealg_choice(
        prob::NonlinearLeastSquaresProblem, u0, p, verbose)
    if isinplace(prob)
        return ImplicitForwardSensitivity()
    else
        return ImplicitForwardSensitivity()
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
# TODO: Add option for which ForwardDiff
@kwdef @concrete struct ImplicitForwardSensitivity <:
                        AbstractAdjointSensitivityAlgorithm{0, true, nothing}
    ad = AutoForwardDiff()
end

for pType in (NonlinearProblem, NonlinearLeastSquaresProblem)
    @eval function _concrete_solve_adjoint(
            prob::$(pType), alg, sensealg::ImplicitForwardSensitivity,
            u0, p, originator::ADOriginator, args...; kwargs...)
        _prob = remake(prob; u0, p)
        sol = solve(_prob, alg, args...; kwargs...)
        proj = ProjectTo(p)

        function ∇nlls_forward_sensitivity(Δ)
            if sensealg.ad isa AutoForwardDiff
                J = ForwardDiff.jacobian(p) do p_
                    solve(remake(prob; u0, p=p_), alg).u
                end
            elseif sensealg.ad isa AutoPolyesterForwardDiff
                J = similar(p, length(sol.u), length(p))
                ck = ForwardDiff.Chunk{ForwardDiff.pickchunksize(length(p))}()
                # Won't work till https://github.com/JuliaDiff/PolyesterForwardDiff.jl/issues/17
                # is resolved
                PolyesterForwardDiff.threaded_jacobian!(J, p, ck) do p_
                    solve(remake(prob; u0, p=p_), alg).u
                end
            else
                error("Not Implemented forward AD: $(sensealg.ad)")
            end
            ∂p = proj(vec(vec(Δ)' * J))
            if originator isa TrackerOriginator || originator isa ReverseDiffOriginator
                return (NoTangent(), NoTangent(), NoTangent(), ∂p, NoTangent(),
                    ntuple(_ -> NoTangent(), length(args))...)
            end
            return (NoTangent(), NoTangent(), NoTangent(), NoTangent(), ∂p,
                NoTangent(), ntuple(_ -> NoTangent(), length(args))...)
        end

        return sol, ∇nlls_forward_sensitivity
    end
end

@kwdef @concrete struct ImplicitFunctionAdjoint <:
                        AbstractAdjointSensitivityAlgorithm{0, true, nothing}
    jacobian_ad = AutoForwardDiff()
    reverse_ad = AutoZygote()
    forward_ad = AutoForwardDiff()
    linsolve = nothing
    linsolve_kwargs = (;)
end

for pType in (NonlinearProblem, NonlinearLeastSquaresProblem)
    @eval function _concrete_solve_adjoint(
            prob::$(pType), alg, sensealg::ImplicitFunctionAdjoint,
            u0, p, originator::ADOriginator, args...; kwargs...)
        isinplace(prob) &&
            error("`ImplicitFunctionAdjoint` does not support inplace algorithms.")

        # FIXME: ReverseDiff drops all fields of the problem
        _prob = remake(prob; u0, p)
        sol = solve(_prob, alg, args...; kwargs...)
        proj = ProjectTo(p)

        function ∇implicit_function(Δ)
            ∂p_ = ImplicitFunctionAdjointProblem(sensealg, _prob, sol, Δ)
            ∂p = ∂p_ === nothing ? NoTangent() : proj(∂p_)
            if originator isa TrackerOriginator || originator isa ReverseDiffOriginator
                return (NoTangent(), NoTangent(), NoTangent(), ∂p, NoTangent(),
                    ntuple(_ -> NoTangent(), length(args))...)
            end
            return (NoTangent(), NoTangent(), NoTangent(), NoTangent(), ∂p,
                NoTangent(), ntuple(_ -> NoTangent(), length(args))...)
        end

        return sol, ∇implicit_function
    end
end
