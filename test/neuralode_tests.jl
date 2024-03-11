@testsetup module NeuralODETestDynamics
using SciMLBase

const u0 = rand(Float32, 2, 32)

const total_energy = sum(abs2, u0; dims=1)

dynamics(u, p, t) = vcat(u[2:2, :], -u[1:1, :])

constraints(u, p, t) = reshape(sum(abs2, u; dims=1) .- total_energy, 1, :)

export dynamics, constraints, u0
end

@testitem "NeuralODE" setup=[NeuralODETestDynamics] begin
    using ComponentArrays, Lux, OrdinaryDiffEq, Random, SciMLSensitivity, Zygote

    model = Chain(Dense(2, 32, tanh), Dense(32, 2))

    node = NeuralODE(model, (0.0f0, 1.0f0), Tsit5();
        sensealg=BacksolveAdjoint(; autojacvec=ReverseDiffVJP()))
    ps, st = Lux.setup(Xoshiro(0), node)
    ps = ComponentArray(ps)

    @test size(last(first(node(u0, ps, st)))) == size(u0)
    gs = Zygote.gradient(sum ∘ first ∘ node, u0, ps, st)
    @test gs[1] !== nothing && !iszero(gs[1])
    @test gs[2] !== nothing && !iszero(gs[2])

    node = NeuralODE(model, (0.0f0, 1.0f0), Tsit5();
        sensealg=InterpolatingAdjoint(; autojacvec=ReverseDiffVJP()))
    ps, st = Lux.setup(Xoshiro(0), node)
    ps = ComponentArray(ps)

    @test size(last(first(node(u0, ps, st)))) == size(u0)
    gs = Zygote.gradient(sum ∘ first ∘ node, u0, ps, st)
    @test gs[1] !== nothing && !iszero(gs[1])
    @test gs[2] !== nothing && !iszero(gs[2])
end

@testitem "Stabilized NeuralODE" setup=[NeuralODETestDynamics] begin
    using ComponentArrays, Lux, OrdinaryDiffEq, Random, SciMLSensitivity, Zygote
end
