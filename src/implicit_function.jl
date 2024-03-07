# This is a prototype for the future implementation in SciMLSensitivity.jl
# This handles several cases
#    1. Nonlinear Equations
#    2. Nonlinear Least Squares
#    3. Steady State Problems
#    4. Unconstrained Optimization

# Assume `f` is a OOP function with signature `f(u, p)`. Solves for `f(u, p) = 0`
# Currently hardcoded for OOP problems
@noinline function ImplicitFunctionAdjointProblem(
        sensealg::ImplicitFunctionAdjoint, f::F, u, p, ∂g∂u;
        jac::JAC=nothing, vjp::VJP=nothing, kwargs...) where {F, JAC, VJP}
    (p === SciMLBase.NullParameters() || p === nothing) &&
        error("Your model does not have parameters, and thus it is impossible to calculate \
               the derivative of the solution with respect to the parameters. Your model \
               must have parameters to use parameter sensitivity calculations!")

    (; linsolve, linsolve_kwargs) = sensealg

    # TODO: sensealg option to force concrete jacobian
    needs_concrete_jac = ifelse(SciMLBase.has_adjoint(f),
        false,
        ifelse(linsolve === nothing, prod(size(u)[1:(ndims(u) - 1)]) ≤ 50,
            __needs_concrete_A(linsolve)))

    # Allocate things

    # Construct a full Jacobian if it is needed
    if needs_concrete_jac
        # N x N x B
        ∂f∂u = jac === nothing ? batched_jacobian(sensealg.jacobian_ad, f, u, p) : jac(u, p)
    else
        ∂f∂u = nothing
    end

    if needs_concrete_jac
        if linsolve === nothing && isempty(linsolve_kwargs)
            A_ = BlockDiagonal(_eachslice(∂f∂u, Val(3)))
            b_ = vec(∂g∂u)
            A_fact = lu!(A_; check=false)
            if issuccess(A_fact)
                λ = A_fact \ b_
            else
                error("LU Factorization failed! Singular Jacobian.")
            end
        else
            error("Not Implemented")
        end
    else
        error("Not Implemented")
    end

    if sensealg.reverse_ad isa AutoZygote
        y, pb_f = Zygote.pullback(f, u, p)
        dgdp = recursive_neg!!(last(pb_f(reshape(λ, size(y)))))
    else
        error("Not Implemented")
    end

    return dgdp
end

function ImplicitFunctionAdjointProblem(
        sensealg::ImplicitFunctionAdjoint, prob::NonlinearLeastSquaresProblem, sol, ∂g∂u)
    if prob.f.vjp !== nothing
        F = @closure (u, p) -> begin
            return reshape(2 .* prob.f.vjp(prob.f(u, p), u, p), :, size(u, 2))
        end
    elseif prob.f.jac !== nothing
        F = @closure (u, p) -> begin
            J = prob.f.jac(u, p)
            if J isa BlockDiagonal
                J_ = reduce((x, y) -> cat(x, y; dims=Val(3)), J.blocks)
                return 2 .* batched_T(J_) ⊠ prob.f(u, p)
            end
            return reshape(2 .* J' * vec(prob.f(u, p)), :, size(u, 2))
        end
    else
        _f = @closure (u, p) -> sum(abs2, prob.f(u, p))
        if sensealg.reverse_ad isa AutoZygote
            F = @closure (u, p) -> first(Zygote.gradient(_f, u, p))
        else
            error("Not Implemented")
        end
    end

    # NOTE: `f.jac` and `f.vjp` are not same as `F.jac` and `F.vjp`
    return ImplicitFunctionAdjointProblem(sensealg, F, sol.u, sol.prob.p, ∂g∂u)
end

function ImplicitFunctionAdjointProblem(
        sensealg::ImplicitFunctionAdjoint, prob::NonlinearProblem, sol, ∂g∂u)
    return ImplicitFunctionAdjointProblem(sensealg, prob, sol, ∂g∂u, sol.alg)
end

# A bit hacky I know
function ImplicitFunctionAdjointProblem(
        sensealg::ImplicitFunctionAdjoint, prob::NonlinearProblem, sol, ∂g∂u, alg)
    return ImplicitFunctionAdjointProblem(
        sensealg, prob.f, sol.u, sol.prob.p, ∂g∂u; jac=prob.f.jac, vjp=prob.f.vjp)
end

function ImplicitFunctionAdjointProblem(
        sensealg::ImplicitFunctionAdjoint, prob::NonlinearProblem,
        sol, ∂g∂u, alg::SimpleNewtonRaphsonProjector)
    J = if prob.f.jac === nothing  # Should be cached from the forward pass
        if alg.ad isa AutoForwardDiff
            batched_jacobian(alg.ad, prob.f, prob.u0, prob.p)
        else
            error("Not implemented yet.")
        end
    else
        prob.f.jac(prob.u0, prob.p)
    end

    if ndims(J) == 3
        ∂F∂λ = BlockDiagonal(_eachslice(J ⊠ batched_T(J), Val(3)))
        ∂g∂λ = vec(reshape(∂g∂u, 1, :, size(J, 3)) ⊠ batched_T(J))
    elseif J isa BlockDiagonal
        ∂F∂λ = J * J'
        J_ = reduce((x, y) -> cat(x, y; dims=Val(3)), J.blocks)
        ∂g∂λ = vec(reshape(∂g∂u, 1, :, size(J_, 3)) ⊠ batched_T(J_))
    else
        error("Not Implemented")
    end

    y = ∂F∂λ' \ ∂g∂λ

    if sensealg.reverse_ad isa AutoZygote
        res, pb_f = Zygote.pullback(prob.f, sol.u, prob.p)
        dgdp = recursive_neg!!(last(pb_f(reshape(y, size(res)))))
    else
        error("Not Implemented")
    end

    return dgdp
end
