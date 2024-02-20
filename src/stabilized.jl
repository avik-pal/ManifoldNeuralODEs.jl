# Stabilized Neural ODE Implementation based off https://github.com/white-alistair/Stabilized-Neural-Differential-Equations
@concrete struct StabilizedODEFunction{iip} <: Function
    f
    Fg
    γ
end

SciMLBase.isinplace(::StabilizedODEFunction{iip}) where {iip} = iip

function (f::StabilizedODEFunction{true})(du, u, p, t)
    g = similar(du)
    F, g = f.Fg(du, u, p, t)
    f.f(du, u, p, t)
    mul!(vec(du), F, vec(g), f.γ, -oneunit(f.γ))
    return du
end

function (f::StabilizedODEFunction{false})(u, p, t)
    F, g = f.Fg(u, p, t)
    return f.f(u, p, t) .- reshape(f.γ * F * vec(g), size(u))
end

function StabilizedODEFunction(f::F, g::G, γ) where {F, G}
    return StabilizedODEFunction(ODEFunction(f), g, γ)
end
function StabilizedODEFunction(odef::ODEFunction, g::G, γ) where {G}
    iip = SciMLBase.isinplace(odef)
    if iip
        Fg = @closure (du, u, p, t) -> begin
            gᵤ = SciMLBase.UJacobianWrapper{true}(g, t, p)
            J = ForwardDiff.jacobian(gᵤ, du, u)
            return J' * pinv(J * J'), du
        end
    else
        Fg = @closure (u, p, t) -> begin
            gᵤ = SciMLBase.UJacobianWrapper{false}(g, t, p)
            J = ForwardDiff.jacobian(gᵤ, u)
            return J' * pinv(J * J'), g(u, p, t)
        end
    end
    return StabilizedODEFunction{iip}(odef, Fg, γ)
end
