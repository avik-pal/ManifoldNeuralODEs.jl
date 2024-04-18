@testsetup module NeuralODETestDynamics
using SciMLBase

const u0 = rand(Float32, 2, 32)

const total_energy = sum(abs2, u0; dims=1)

dynamics(u, p, t) = vcat(u[2:2, :], -u[1:1, :])

constraints(u, t) = reshape(sum(abs2, u; dims=1) .- total_energy, 1, :)

constraints_jac(u, t) = reshape(2 .* u, 1, size(u)...)

export dynamics, constraints, constraints_jac, u0
end

@testitem "NeuralODE" setup=[NeuralODETestDynamics] begin
    using ComponentArrays, Lux, OrdinaryDiffEq, Random, SciMLSensitivity, Zygote

    @testset "Regular" begin
        model = Chain(Dense(2, 32, tanh; init_weight=identity_init),
            Dense(32, 2; init_weight=identity_init))

        for adjoint_alg in (BacksolveAdjoint, InterpolatingAdjoint),
            autojacvec in (ReverseDiffVJP(true), ReverseDiffVJP(false), ZygoteVJP())

            sensealg = adjoint_alg(; autojacvec)

            node = NeuralODE(
                model, (0.0f0, 1.0f0), Tsit5(); sensealg, abstol=1e-3, reltol=1e-3)
            ps, st = Lux.setup(Xoshiro(0), node)
            ps = ComponentArray(ps)

            @test size(last(first(node(u0, ps, st)))) == size(u0)
            gs = Zygote.gradient(sum ∘ first ∘ node, u0, ps, st)
            @test gs[1] !== nothing && !iszero(gs[1])
            @test gs[2] !== nothing && !iszero(gs[2])
        end
    end

    @testset "Augmented" begin
        model = Chain(Dense(4, 32, tanh; init_weight=identity_init),
            Dense(32, 4; init_weight=identity_init))

        for adjoint_alg in (BacksolveAdjoint, InterpolatingAdjoint),
            autojacvec in (ReverseDiffVJP(true), ReverseDiffVJP(false), ZygoteVJP())

            sensealg = adjoint_alg(; autojacvec)

            node = NeuralODE(model, (0.0f0, 1.0f0), Tsit5(); augment_dim=(2,),
                sensealg, abstol=1e-3, reltol=1e-3)
            ps, st = Lux.setup(Xoshiro(0), node)
            ps = ComponentArray(ps)

            @test size(last(first(node(u0, ps, st)))) == size(cat(
                u0, zeros(Float32, 2, size(u0, ndims(u0))); dims=Val(ndims(u0) - 1)))
            gs = Zygote.gradient(sum ∘ first ∘ node, u0, ps, st)
            @test gs[1] !== nothing && !iszero(gs[1])
            @test gs[2] !== nothing && !iszero(gs[2])
        end
    end
end

@testitem "Stabilized NeuralODE" setup=[NeuralODETestDynamics] begin
    using ComponentArrays, Lux, OrdinaryDiffEq, Random, SciMLSensitivity, Zygote

    @testset "Regular" begin
        model = Chain(Dense(2, 32, tanh; init_weight=identity_init),
            Dense(32, 2; init_weight=identity_init))

        for adjoint_alg in (BacksolveAdjoint, InterpolatingAdjoint),
            autojacvec in (ReverseDiffVJP(true), ReverseDiffVJP(false), ZygoteVJP()),
            manifold_jacobian in (constraints_jac, nothing)

            manifold_jacobian === nothing && autojacvec isa ReverseDiffVJP{true} && continue

            sensealg = adjoint_alg(; autojacvec)

            node = StabilizedNeuralODE(
                model, constraints, 1.0f0, (0.0f0, 1.0f0), Tsit5(); sensealg,
                manifold_jacobian, abstol=1e-3, reltol=1e-3, maxiters=10)
            ps, st = Lux.setup(Xoshiro(0), node)
            ps = ComponentArray(ps)

            @test size(last(first(node(u0, ps, st)))) == size(u0)
            gs = Zygote.gradient(sum ∘ first ∘ node, u0, ps, st)
            @test gs[1] !== nothing && !iszero(gs[1])
            @test gs[2] !== nothing && !iszero(gs[2])
        end
    end

    @testset "Augmented" begin
        model = Chain(Dense(4, 32, tanh; init_weight=identity_init),
            Dense(32, 4; init_weight=identity_init))

        for adjoint_alg in (BacksolveAdjoint, InterpolatingAdjoint),
            autojacvec in (ReverseDiffVJP(true), ReverseDiffVJP(false), ZygoteVJP()),
            manifold_jacobian in (constraints_jac, nothing)

            manifold_jacobian === nothing && autojacvec isa ReverseDiffVJP{true} && continue

            sensealg = adjoint_alg(; autojacvec)

            node = StabilizedNeuralODE(
                model, constraints, 1.0f0, (0.0f0, 1.0f0), Tsit5(); augment_dim=(2,),
                sensealg, manifold_jacobian, abstol=1e-3, reltol=1e-3, maxiters=10)
            ps, st = Lux.setup(Xoshiro(0), node)
            ps = ComponentArray(ps)

            @test size(last(first(node(u0, ps, st)))) == size(cat(
                u0, zeros(Float32, 2, size(u0, ndims(u0))); dims=Val(ndims(u0) - 1)))
            gs = Zygote.gradient(sum ∘ first ∘ node, u0, ps, st)
            @test gs[1] !== nothing && !iszero(gs[1])
            @test gs[2] !== nothing && !iszero(gs[2])
        end
    end
end

@testitem "Hamiltonian NeuralODE" setup=[NeuralODETestDynamics] begin
    using ADTypes, ComponentArrays, Lux, ForwardDiff, OrdinaryDiffEq, Random,
          SciMLSensitivity, Zygote

    @testset "Regular" begin
        model = Chain(Dense(2, 32, tanh; init_weight=identity_init),
            Dense(32, 1; init_weight=identity_init))

        for adjoint_alg in (BacksolveAdjoint, InterpolatingAdjoint),
            autojacvec in (ReverseDiffVJP(true), ReverseDiffVJP(false), ZygoteVJP()),
            manifold_jacobian in (constraints_jac, nothing),
            gradient_ad in (AutoZygote(), AutoForwardDiff())

            manifold_jacobian === nothing && autojacvec isa ReverseDiffVJP{true} && continue

            sensealg = adjoint_alg(; autojacvec)

            node = NeuralHamiltonianODE(model, (0.0f0, 1.0f0), Tsit5(); gradient_ad,
                sensealg, abstol=1e-3, reltol=1e-3)
            ps, st = Lux.setup(Xoshiro(0), node)
            ps = ComponentArray(ps)

            @test size(last(first(node(u0, ps, st)))) == size(u0)
            gs = Zygote.gradient(sum ∘ first ∘ node, u0, ps, st)
            @test gs[1] !== nothing && !iszero(gs[1])
            @test gs[2] !== nothing && !iszero(gs[2])
        end
    end

    @testset "Augmented" begin
        model = Chain(Dense(4, 32, tanh; init_weight=identity_init),
            Dense(32, 1; init_weight=identity_init))

        for adjoint_alg in (BacksolveAdjoint, InterpolatingAdjoint),
            autojacvec in (ReverseDiffVJP(true), ReverseDiffVJP(false), ZygoteVJP()),
            manifold_jacobian in (constraints_jac, nothing),
            gradient_ad in (AutoZygote(), AutoForwardDiff())

            manifold_jacobian === nothing && autojacvec isa ReverseDiffVJP{true} && continue

            sensealg = adjoint_alg(; autojacvec)

            node = NeuralHamiltonianODE(model, (0.0f0, 1.0f0), Tsit5(); augment_dim=(2,),
                gradient_ad, sensealg, abstol=1e-3, reltol=1e-3)
            ps, st = Lux.setup(Xoshiro(0), node)
            ps = ComponentArray(ps)

            @test size(last(first(node(u0, ps, st)))) == size(cat(
                u0, zeros(Float32, 2, size(u0, ndims(u0))); dims=Val(ndims(u0) - 1)))
            gs = Zygote.gradient(sum ∘ first ∘ node, u0, ps, st)
            @test gs[1] !== nothing && !iszero(gs[1])
            @test gs[2] !== nothing && !iszero(gs[2])
        end
    end
end

@testitem "Manifold Projected NeuralODE" setup=[NeuralODETestDynamics] begin
    using ADTypes, ComponentArrays, Lux, ForwardDiff, OrdinaryDiffEq, Random,
          SciMLSensitivity, Zygote

    @testset "Regular" begin
        model = Chain(Dense(2, 32, tanh; init_weight=identity_init),
            Dense(32, 2; init_weight=identity_init))

        for adjoint_alg in (BacksolveAdjoint, InterpolatingAdjoint),
            autojacvec in (ReverseDiffVJP(true), ReverseDiffVJP(false),),
            manifold_jacobian in (constraints_jac, nothing)

            manifold_jacobian === nothing && autojacvec isa ReverseDiffVJP{true} && continue

            sensealg = adjoint_alg(; autojacvec)

            node = ManifoldProjectedNeuralODE(model, constraints, (0.0f0, 1.0f0), Tsit5();
                jacobian_ad=AutoForwardDiff(), sensealg, abstol=1e-3, reltol=1e-3)
            ps, st = Lux.setup(Xoshiro(0), node)
            ps = ComponentArray(ps)

            @test size(last(first(node(u0, ps, st)))) == size(u0)
            gs = Zygote.gradient(sum ∘ first ∘ node, u0, ps, st)
            @test gs[1] !== nothing && !iszero(gs[1])
            @test gs[2] !== nothing && !iszero(gs[2])
        end
    end

    @testset "Augmented" begin
        model = Chain(Dense(4, 32, tanh; init_weight=identity_init),
            Dense(32, 4; init_weight=identity_init))

        for adjoint_alg in (BacksolveAdjoint, InterpolatingAdjoint),
            autojacvec in (ReverseDiffVJP(true), ReverseDiffVJP(false),),
            manifold_jacobian in (constraints_jac, nothing)

            manifold_jacobian === nothing && autojacvec isa ReverseDiffVJP{true} && continue

            sensealg = adjoint_alg(; autojacvec)

            node = ManifoldProjectedNeuralODE(
                model, constraints, (0.0f0, 1.0f0), Tsit5(); augment_dim=(2,),
                jacobian_ad=AutoForwardDiff(), sensealg, abstol=1e-3, reltol=1e-3)
            ps, st = Lux.setup(Xoshiro(0), node)
            ps = ComponentArray(ps)

            @test size(last(first(node(u0, ps, st)))) == size(cat(
                u0, zeros(Float32, 2, size(u0, ndims(u0))); dims=Val(ndims(u0) - 1)))
            gs = Zygote.gradient(sum ∘ first ∘ node, u0, ps, st)
            @test gs[1] !== nothing && !iszero(gs[1])
            @test gs[2] !== nothing && !iszero(gs[2])
        end
    end
end
