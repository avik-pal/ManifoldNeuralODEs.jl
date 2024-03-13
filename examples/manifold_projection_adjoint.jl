using ADTypes, CairoMakie, OrdinaryDiffEq, LinearAlgebra, ManifoldNeuralODEs,
      NonlinearSolve, SciMLSensitivity, Lux, Random, Optimisers, Zygote, Test,
      ComponentArrays, FastClosures, ForwardDiff, FiniteDiff, DiffEqBase

u0_1 = rand(Float32, 1, 3)
p = [1.0f0]
u0_2 = sqrt.(5.0 .- u0_1 .^ 2)
u0 = vcat(u0_1, u0_2)

f(u, p, t) = vcat(u[2:2, :], -u[1:1, :] .* p[1])

g(u, p, t) = reshape(u[1, :] .^ 2 .+ u[2, :] .^ 2 .- 5.0, 1, :)

g_jac(u, p, t) = reshape(2 .* u, 1, size(u)...)

cb = SingleFactorizeManifoldProjection(g; save=false, abstol=1e-6, reltol=1e-3)
prob = ODEProblem(f, u0, (0.0f0, 1.0f0), p)
sol_true = solve(prob, Vern9(); callback=cb, saveat=0.1)

p_init = vcat([1.2f0], rand(Float32, 1000))

loss_function = (p) -> begin
    cb = SingleFactorizeManifoldProjection(g; save=false, abstol=1e-6, reltol=1e-3)
    prob = ODEProblem(f, u0, (0.0f0, 1.0f0), p)
    sensealg = ManifoldGradientFreeAdjoint(BacksolveAdjoint(; autojacvec=ZygoteVJP()))
    sol = solve(prob, Vern9(); callback=cb, save_everystep=false,
        save_end=true, saveat=sol_true.t, sensealg)
    loss = 0.0f0
    for i in eachindex(sol_true.u)
        loss += sum(abs2, sol.u[i] .- sol_true.u[i])
    end
    return loss
end

loss_function(p_init)

@time Zygote.gradient(loss_function, p_init)

@time ForwardDiff.gradient(loss_function, p_init)

cb = SingleFactorizeManifoldProjection(g; save=false, abstol=1e-6, reltol=1e-3)
prob = ODEProblem(f, u0, (0.0f0, 1.0f0), p_init)
sensealg = BacksolveAdjoint(; autojacvec=ZygoteVJP())

# sol = solve(prob, Tsit5(); callback=cb, sensealg)
sol = solve(prob, Vern9(); callback=cb, save_everystep=false,
    save_end=true, saveat=sol_true.t, sensealg)

dg_discrete = (out, u, p, t, i) -> begin
    vec(out) .= 2 .* vec(u .- sol_true.u[i])
end

adjoint_sensitivities(sol, Vern9(); t=sol_true.t, dgdu_discrete=dg_discrete,
    sensealg=InterpolatingAdjoint(; autojacvec=ZygoteVJP()))

sol = solve(prob, Vern9(); callback=cb, save_everystep=false,
    save_end=true, saveat=sol_true.t, sensealg)
# loss = 0.0f0
# for i in eachindex(sol_true.u)
#     loss += mean(abs2, sol.u[i] .- sol_true.u[i])
# end
# return loss / length(sol_true.u)