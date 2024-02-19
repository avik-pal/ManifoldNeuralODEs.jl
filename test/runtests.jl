using ManifoldNeuralODEs
using Test
using Aqua

@testset "ManifoldNeuralODEs.jl" begin
    @testset "Code quality (Aqua.jl)" begin
        Aqua.test_all(ManifoldNeuralODEs)
    end
    # Write your tests here.
end
