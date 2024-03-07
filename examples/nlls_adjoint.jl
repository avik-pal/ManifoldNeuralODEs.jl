using SciMLSensitivity, ManifoldNeuralODEs, NonlinearSolve
using FiniteDiff, ForwardDiff, Zygote

true_function(x, θ) = @. θ[1] * exp(θ[2] * x) * cos(θ[3] * x + θ[4])

const θ_true = [1.0, 0.1, 2.0, 0.5]
const x = [-1.0, -0.5, 0.0, 0.5, 1.0]
const y_target = true_function(x, θ_true)

function loss_function(θ, p)
    ŷ = true_function(p, θ)
    return ŷ .- y_target
end

θ_init = θ_true .+ 0.1

function obj(p)
    prob_oop = NonlinearLeastSquaresProblem{false}(loss_function, θ_init, p)
    sol = solve(prob_oop, SimpleGaussNewton(); sensealg = ImplicitForwardSensitivity())
    return sum(abs2, sol.u)
end

@btime finitediff = FiniteDiff.finite_difference_gradient(obj, x)

@btime fdiff1 = ForwardDiff.gradient(obj, x)

@btime gs_zyg = Zygote.gradient(obj, x)


function obj2(p; sensealg = ImplicitForwardSensitivity())
    ff(u, p) = u .^ 2 .- p[1]
    prob_oop = NonlinearProblem{false}(ff, rand(5), p)
    sol = solve(prob_oop, SimpleNewtonRaphson(); sensealg)
    return sum(abs2, sol.u)
end

p = [4.0]

obj2(p)

ForwardDiff.gradient(obj2, p)

Zygote.gradient(obj2, p)


Zygote.gradient(p -> obj2(p; sensealg = ImplicitFunctionAdjoint()), p)
