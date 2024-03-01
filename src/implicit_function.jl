# function allocate_implicit_function_diffcache() end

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
            # FIXME: BlockDiagonal is a pretty weird library throws singular exception but Array works
            A_ = Array(BlockDiagonal(_eachslice(∂f∂u, Val(3))))
            b_ = vec(∂g∂u)
            A_fact = lu!(A_; check = false)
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
        dgdp = recursive_neg!(last(pb_f(reshape(λ, size(y)))))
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

# TODO: Do for `prob::NonlinearProblem` and `prob::SteadyStateProblem` as well
