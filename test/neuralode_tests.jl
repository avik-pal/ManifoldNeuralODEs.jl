@testsnippet NeuralODETestDynamics begin
    using ManifoldNeuralODEs

    u0 = rand(Float32, 2, 32)

    dynamics(u, p, t) = vcat(u[2:2, :], -u[1:1, :])

    constraints(u, t) = reshape(sum(abs2, u; dims=1), 1, :)

    constraints_jac(u, t) = reshape(2 .* u, 1, size(u)...)

    TEST_SETUP = [(TrackerAdjoint(), constraints_jac), (TrackerAdjoint(), nothing)]

    # Setup some mock data for multiple_shooting
    target = [rand(Float32, 2, 32) for _ = 1:32]
    tsteps = range(0.0f0, 1.0f0, 32)
end

@testitem "Neural ODE" setup = [NeuralODETestDynamics] begin
    using ComponentArrays, ManifoldNeuralODEs, StableRNGs, ForwardDiff, Zygote

    model = Chain(Dense(2 => 32, tanh), Dense(32 => 2))

    @testset for (sensealg, manifold_jacobian) in TEST_SETUP
        node = NeuralODE(model, (0.0f0, 1.0f0); sensealg)

        ps, st = Lux.setup(StableRNG(0), node)
        ps = ComponentArray(ps)

        @test size(last(first(node(u0, ps, st)).u)) == size(u0)

        ∂x, ∂ps = Zygote.gradient(u0, ps) do x, p
            ŷ, _ = node(x, p, st)
            return sum(abs2, ŷ.u[end])
        end

        ∂x_fd = ForwardDiff.gradient(u0) do x
            ŷ, _ = node(x, ps, st)
            return sum(abs2, ŷ.u[end])
        end
        ∂ps_fd = ForwardDiff.gradient(ps) do p
            ŷ, _ = node(u0, p, st)
            return sum(abs2, ŷ.u[end])
        end

        @test ∂x ≈ ∂x_fd atol = 1e-3 rtol = 1e-3
        @test ∂ps ≈ ∂ps_fd atol = 1e-3 rtol = 1e-3

        @testset "Multiple Shooting" begin
            loss, sol, _, _ = multiple_shooting(node, ps, st, target, tsteps)
            @test loss isa Real
            @test sol isa NeuralODESolution

            ∂ps = only(Zygote.gradient(ps) do p
                return first(multiple_shooting(node, p, st, target, tsteps))
            end)
            @test ∂ps !== nothing && all(isfinite, ∂ps) && all(≤(1.0f5), abs.(∂ps))
        end
    end
end

@testitem "Augmented Neural ODE" setup = [NeuralODETestDynamics] begin
    using ComponentArrays, ManifoldNeuralODEs, StableRNGs, ForwardDiff, Zygote

    model = Chain(Dense(4 => 32, tanh), Dense(32 => 4))

    @testset for (sensealg, manifold_jacobian) in TEST_SETUP
        node = NeuralODE(model, (0.0f0, 1.0f0); sensealg, augment_dim=(2,))

        ps, st = Lux.setup(StableRNG(0), node)
        ps = ComponentArray(ps)

        @test size(last(first(node(u0, ps, st)).u)) == (4, 32)

        ∂x, ∂ps = Zygote.gradient(u0, ps) do x, p
            ŷ, _ = node(x, p, st)
            return sum(abs2, ŷ.u[end])
        end

        ∂x_fd = ForwardDiff.gradient(u0) do x
            ŷ, _ = node(x, ps, st)
            return sum(abs2, ŷ.u[end])
        end
        ∂ps_fd = ForwardDiff.gradient(ps) do p
            ŷ, _ = node(u0, p, st)
            return sum(abs2, ŷ.u[end])
        end

        @test ∂x ≈ ∂x_fd atol = 1e-3 rtol = 1e-3
        @test ∂ps ≈ ∂ps_fd atol = 1e-3 rtol = 1e-3

        @testset "Multiple Shooting" begin
            loss, sol, _, _ = multiple_shooting(node, ps, st, target, tsteps)
            @test loss isa Real
            @test sol isa NeuralODESolution

            ∂ps = only(Zygote.gradient(ps) do p
                return first(multiple_shooting(node, p, st, target, tsteps))
            end)
            @test ∂ps !== nothing && all(isfinite, ∂ps) && all(≤(1.0f5), abs.(∂ps))
        end
    end
end

@testitem "Stabilized Neural ODE" setup = [NeuralODETestDynamics] begin
    using ComponentArrays, ManifoldNeuralODEs, StableRNGs, Zygote, Statistics

    model = Chain(Dense(2 => 32, tanh), Dense(32 => 2))

    @testset for (sensealg, manifold_jacobian) in TEST_SETUP
        node = StabilizedNeuralODE(
            model,
            constraints,
            1.0f0,
            (0.0f0, 1.0f0),
            Tsit5();
            sensealg,
            manifold_jacobian,
        )

        ps, st = Lux.setup(StableRNG(0), node)
        ps = ComponentArray(ps)

        @test size(last(first(node(u0, ps, st)).u)) == size(u0)

        sol = first(node(u0, ps, st))
        init_g = node.g(u0, first(node.tspan))
        cons_vals = [g .- init_g for g in constraints.(sol.u, sol.t)]
        @test median(maximum(abs, cons_val) for cons_val in cons_vals) < 0.5

        ∂x, ∂ps = Zygote.gradient(u0, ps) do x, p
            ŷ, _ = node(x, p, st)
            return sum(abs2, ŷ.u[end])
        end

        @test ∂x !== nothing && all(isfinite, ∂x) && all(≤(1.0f5), abs.(∂x))
        @test ∂ps !== nothing && all(isfinite, ∂ps) && all(≤(1.0f5), abs.(∂ps))

        @testset "Multiple Shooting" begin
            loss, sol, _, _ = multiple_shooting(node, ps, st, target, tsteps)
            @test loss isa Real
            @test sol isa NeuralODESolution

            ∂ps = only(Zygote.gradient(ps) do p
                return first(multiple_shooting(node, p, st, target, tsteps))
            end)
            @test ∂ps !== nothing && all(isfinite, ∂ps) && all(≤(1.0f5), abs.(∂ps))
        end
    end
end

@testitem "Augmented Stabilized Neural ODE" setup = [NeuralODETestDynamics] begin
    using ComponentArrays, ManifoldNeuralODEs, StableRNGs, Zygote, Statistics

    model = Chain(Dense(4 => 32, tanh), Dense(32 => 4))

    @testset for (sensealg, manifold_jacobian) in TEST_SETUP
        node = StabilizedNeuralODE(
            model,
            constraints,
            1.0f0,
            (0.0f0, 1.0f0);
            sensealg,
            manifold_jacobian,
            augment_dim=(2,),
        )

        ps, st = Lux.setup(StableRNG(0), node)
        ps = ComponentArray(ps)

        @test size(last(first(node(u0, ps, st)).u)) == (4, 32)

        sol = first(node(u0, ps, st))
        init_g = node.g(u0, first(node.tspan))
        us = [u[1:2, :] for u in sol.u]
        cons_vals = [g .- init_g for g in constraints.(us, sol.t)]
        @test median(maximum(abs, cons_val) for cons_val in cons_vals) < 0.5

        ∂x, ∂ps = Zygote.gradient(u0, ps) do x, p
            ŷ, _ = node(x, p, st)
            return sum(abs2, ŷ.u[end])
        end

        @test ∂x !== nothing && all(isfinite, ∂x) && all(≤(1.0f5), abs.(∂x))
        @test ∂ps !== nothing && all(isfinite, ∂ps) && all(≤(1.0f5), abs.(∂ps))

        @testset "Multiple Shooting" begin
            loss, sol, _, _ = multiple_shooting(node, ps, st, target, tsteps)
            @test loss isa Real
            @test sol isa NeuralODESolution

            ∂ps = only(Zygote.gradient(ps) do p
                return first(multiple_shooting(node, p, st, target, tsteps))
            end)
            @test ∂ps !== nothing && all(isfinite, ∂ps) && all(≤(1.0f5), abs.(∂ps))
        end
    end
end

@testitem "Manifold Projected Neural ODE" setup = [NeuralODETestDynamics] begin
    using ComponentArrays, ManifoldNeuralODEs, StableRNGs, Zygote, Statistics

    model = Chain(Dense(2 => 32, tanh), Dense(32 => 2))

    @testset for (sensealg, manifold_jacobian) in TEST_SETUP
        node = ManifoldProjectedNeuralODE(
            model,
            constraints,
            (0.0f0, 1.0f0);
            sensealg,
            manifold_jacobian,
        )

        ps, st = Lux.setup(StableRNG(0), node)
        ps = ComponentArray(ps)

        @test size(last(first(node(u0, ps, st)).u)) == size(u0)

        sol = first(node(u0, ps, st))
        init_g = node.g(u0, first(node.tspan))
        cons_vals = [g .- init_g for g in constraints.(sol.u, sol.t)]
        @test maximum(maximum(abs, cons_val) for cons_val in cons_vals) < 0.05

        ∂x, ∂ps = Zygote.gradient(u0, ps) do x, p
            ŷ, _ = node(x, p, st)
            return sum(abs2, ŷ.u[end])
        end

        @test ∂x !== nothing && all(isfinite, ∂x) && all(≤(1.0f5), abs.(∂x))
        @test ∂ps !== nothing && all(isfinite, ∂ps) && all(≤(1.0f5), abs.(∂ps))

        @testset "Multiple Shooting" begin
            loss, sol, _, _ = multiple_shooting(node, ps, st, target, tsteps)
            @test loss isa Real
            @test sol isa NeuralODESolution

            ∂ps = only(Zygote.gradient(ps) do p
                return first(multiple_shooting(node, p, st, target, tsteps))
            end)
            @test ∂ps !== nothing && all(isfinite, ∂ps) && all(≤(1.0f5), abs.(∂ps))
        end
    end
end

@testitem "Augmented Manifold Projected Neural ODE" setup = [NeuralODETestDynamics] begin
    using ComponentArrays, ManifoldNeuralODEs, StableRNGs, Zygote, Statistics

    model = Chain(Dense(4 => 32, tanh), Dense(32 => 4))

    @testset for (sensealg, manifold_jacobian) in TEST_SETUP
        node = ManifoldProjectedNeuralODE(
            model,
            constraints,
            (0.0f0, 1.0f0);
            sensealg,
            manifold_jacobian,
            augment_dim=(2,),
        )

        ps, st = Lux.setup(StableRNG(0), node)
        ps = ComponentArray(ps)

        @test size(last(first(node(u0, ps, st)).u)) == (4, 32)

        sol = first(node(u0, ps, st))
        init_g = node.g(u0, first(node.tspan))
        us = [u[1:2, :] for u in sol.u]
        cons_vals = [g .- init_g for g in constraints.(us, sol.t)]
        @test_broken maximum(maximum(abs, cons_val) for cons_val in cons_vals) < 0.05

        ∂x, ∂ps = Zygote.gradient(u0, ps) do x, p
            ŷ, _ = node(x, p, st)
            return sum(abs2, ŷ.u[end])
        end

        @test ∂x !== nothing && all(isfinite, ∂x) && all(≤(1.0f5), abs.(∂x))
        @test ∂ps !== nothing && all(isfinite, ∂ps) && all(≤(1.0f5), abs.(∂ps))

        @testset "Multiple Shooting" begin
            loss, sol, _, _ = multiple_shooting(node, ps, st, target, tsteps)
            @test loss isa Real
            @test sol isa NeuralODESolution

            ∂ps = only(Zygote.gradient(ps) do p
                return first(multiple_shooting(node, p, st, target, tsteps))
            end)
            @test ∂ps !== nothing && all(isfinite, ∂ps) && all(≤(1.0f5), abs.(∂ps))
        end
    end
end
