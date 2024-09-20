begin
    import Pkg
    Pkg.activate(@__DIR__)
    push!(LOAD_PATH, joinpath(@__DIR__, ".."))
    @info "Current Environment Stack:" LOAD_PATH
end

if @isdefined(includet)
    includet("common.jl")
else
    include("common.jl")
end

using ManifoldNeuralODEs, OrdinaryDiffEq, LinearAlgebra
using CairoMakie

function pendulum(u, p, t)
    x, dx, y, dy, T, z = u
    g, L = p
    return [
        dx,
        T * x,
        dy,
        y * T - g,
        2 * (dx^2 + dy^2 + y * (y * T - g) + T * x^2),
        z * (z - 0.1) * (z + 0.1) + (x^2 + y^2 - L^2)
    ]
end

prob = ODEProblem(
    ODEFunction{false}(pendulum; mass_matrix=Diagonal([1, 1, 1, 1, 0, 1])),
    [1.0, 0.0, 0.0, 0.0, 0.0, -0.1], (0.0, 10.0), [9.81, 1.0])

sol = solve(prob, Rodas5P(); abstol=1e-12, reltol=1e-12)

plot(sol)
