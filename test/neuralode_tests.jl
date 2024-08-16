@testsetup module NeuralODETestDynamics

using ManifoldNeuralODEs

u0 = rand(Float32, 2, 32)

total_energy = sum(abs2, u0; dims=1)

dynamics(u, p, t) = vcat(u[2:2, :], -u[1:1, :])

constraints(u, t) = reshape(sum(abs2, u; dims=1) .- total_energy, 1, :)

constraints_jac(u, t) = reshape(2 .* u, 1, size(u)...)

TEST_SETUP = [(TrackerAdjoint(), constraints_jac), (TrackerAdjoint(), nothing)]

export u0, total_energy, dynamics, constraints, constraints_jac, TEST_SETUP

end

@testitem "Neural ODE" setup=[NeuralODETestDynamics] begin
    using ComponentArrays, ManifoldNeuralODEs, StableRNGs, ForwardDiff, Zygote

    model = Chain(Dense(2 => 32, tanh), Dense(32 => 2))

    for (sensealg, manifold_jacobian) in TEST_SETUP
        node = NeuralODE(model, (0.0f0, 1.0f0); sensealg)

        ps, st = Lux.setup(StableRNG(0), node)
        ps = ComponentArray(ps)

        @test size(last(first(node(u0, ps, st)).u)) == size(u0)

        ∂x, ∂ps = Zygote.gradient(u0, ps) do x, p
            ŷ, _ = node(x, p, st)
            return sum(abs2, ŷ[:, :, end])
        end

        ∂x_fd = ForwardDiff.gradient(u0) do x
            ŷ, _ = node(x, ps, st)
            return sum(abs2, ŷ[:, :, end])
        end
        ∂ps_fd = ForwardDiff.gradient(ps) do p
            ŷ, _ = node(u0, p, st)
            return sum(abs2, ŷ[:, :, end])
        end

        @test ∂x≈∂x_fd atol=1e-3 rtol=1e-3
        @test ∂ps≈∂ps_fd atol=1e-3 rtol=1e-3
    end
end

@testitem "Augmented Neural ODE" setup=[NeuralODETestDynamics] begin
    using ComponentArrays, ManifoldNeuralODEs, StableRNGs, ForwardDiff, Zygote

    model = Chain(Dense(4 => 32, tanh), Dense(32 => 4))

    for (sensealg, manifold_jacobian) in TEST_SETUP
        node = NeuralODE(model, (0.0f0, 1.0f0); sensealg, augment_dim=(2,))

        ps, st = Lux.setup(StableRNG(0), node)
        ps = ComponentArray(ps)

        @test size(last(first(node(u0, ps, st)).u)) == (4, 32)

        ∂x, ∂ps = Zygote.gradient(u0, ps) do x, p
            ŷ, _ = node(x, p, st)
            return sum(abs2, ŷ[:2, :, end])
        end

        ∂x_fd = ForwardDiff.gradient(u0) do x
            ŷ, _ = node(x, ps, st)
            return sum(abs2, ŷ[:2, :, end])
        end
        ∂ps_fd = ForwardDiff.gradient(ps) do p
            ŷ, _ = node(u0, p, st)
            return sum(abs2, ŷ[:2, :, end])
        end

        @test ∂x≈∂x_fd atol=1e-3 rtol=1e-3
        @test ∂ps≈∂ps_fd atol=1e-3 rtol=1e-3
    end
end

@testitem "Stabilized Neural ODE" setup=[NeuralODETestDynamics] begin
    using ComponentArrays, ManifoldNeuralODEs, StableRNGs, ForwardDiff, Zygote, Statistics

    model = Chain(Dense(2 => 32, tanh), Dense(32 => 2))

    for (sensealg, manifold_jacobian) in TEST_SETUP
        node = StabilizedNeuralODE(
            model, constraints, 1.0f0, (0.0f0, 1.0f0); sensealg, manifold_jacobian)

        ps, st = Lux.setup(StableRNG(0), node)
        ps = ComponentArray(ps)

        @test size(last(first(node(u0, ps, st)).u)) == size(u0)

        ∂x, ∂ps = Zygote.gradient(u0, ps) do x, p
            ŷ, _ = node(x, p, st)
            return sum(abs2, ŷ[:, :, end])
        end

        ∂x_fd = ForwardDiff.gradient(u0) do x
            ŷ, _ = node(x, ps, st)
            return sum(abs2, ŷ[:, :, end])
        end
        ∂ps_fd = ForwardDiff.gradient(ps) do p
            ŷ, _ = node(u0, p, st)
            return sum(abs2, ŷ[:, :, end])
        end

        # These won't be super accruate
        @test mean(abs, ∂x .- ∂x_fd) < 1e-1
        @test mean(abs, ∂ps .- ∂ps_fd) < 1e-1
    end
end

@testitem "Augmented Stabilized Neural ODE" setup=[NeuralODETestDynamics] begin
    using ComponentArrays, ManifoldNeuralODEs, StableRNGs, ForwardDiff, Zygote, Statistics

    model = Chain(Dense(4 => 32, tanh), Dense(32 => 4))

    for (sensealg, manifold_jacobian) in TEST_SETUP
        node = StabilizedNeuralODE(model, constraints, 1.0f0, (0.0f0, 1.0f0);
            sensealg, manifold_jacobian, augment_dim=(2,))

        ps, st = Lux.setup(StableRNG(0), node)
        ps = ComponentArray(ps)

        @test size(last(first(node(u0, ps, st)).u)) == (4, 32)

        ∂x, ∂ps = Zygote.gradient(u0, ps) do x, p
            ŷ, _ = node(x, p, st)
            return sum(abs2, ŷ[:2, :, end])
        end

        ∂x_fd = ForwardDiff.gradient(u0) do x
            ŷ, _ = node(x, ps, st)
            return sum(abs2, ŷ[:2, :, end])
        end
        ∂ps_fd = ForwardDiff.gradient(ps) do p
            ŷ, _ = node(u0, p, st)
            return sum(abs2, ŷ[:2, :, end])
        end

        # These won't be super accruate
        @test mean(abs, ∂x .- ∂x_fd) < 1e-1
        @test mean(abs, ∂ps .- ∂ps_fd) < 1e-1
    end
end
