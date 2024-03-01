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

@kwdef @concrete struct ImplicitFunctionAdjoint <:
                        AbstractAdjointSensitivityAlgorithm{0, true, nothing}
    batchsize::Int  # ReverseDiff Problem, this must be specified
    jacobian_ad = AutoForwardDiff()
    reverse_ad = AutoZygote()
    forward_ad = AutoForwardDiff()
    linsolve = nothing
    linsolve_kwargs = (;)
end

function _concrete_solve_adjoint(
        prob::NonlinearLeastSquaresProblem, alg, sensealg::ImplicitFunctionAdjoint,
        u0, p, originator::ADOriginator, args...; kwargs...)
    was_scalar = false
    if p isa Number # See https://github.com/SciML/DiffEqBase.jl/issues/1013
        was_scalar = true
        p = [p]
    end
    isinplace(prob) &&
        error("`ImplicitFunctionAdjoint` does not support inplace algorithms.")

    # FIXME: ReverseDiff drops all fields of the problem

    u0 = reshape(u0, :, sensealg.batchsize)  # ReverseDiff Problem flattens everything

    _prob = remake(prob; u0, p)
    sol = solve(_prob, alg, args...; kwargs...)
    proj = ProjectTo(p)

    function ∇implicit_function(Δ)
        ∂p_ = ImplicitFunctionAdjointProblem(
            sensealg, _prob, sol, reshape(Δ, :, sensealg.batchsize))
        ∂p = ∂p_ === nothing ? NoTangent() : proj(∂p_)
        (was_scalar && !(∂p isa NoTangent())) && (∂p = ∂p[1])
        if originator isa TrackerOriginator || originator isa ReverseDiffOriginator
            return (NoTangent(), NoTangent(), NoTangent(), ∂p, NoTangent(),
                ntuple(_ -> NoTangent(), length(args))...)
        end
        return (NoTangent(), NoTangent(), NoTangent(), NoTangent(), ∂p,
            NoTangent(), ntuple(_ -> NoTangent(), length(args))...)
    end

    return sol, ∇implicit_function
end
