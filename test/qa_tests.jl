@testitem "Quality Assurance" begin
    using Aqua, ExplicitImports

    Aqua.test_all(ManifoldNeuralODEs; ambiguities=(; broken=true), piracies=(; broken=true))

    @test ExplicitImports.check_no_implicit_imports(ManifoldNeuralODEs) === nothing
    @test_broken ExplicitImports.check_no_stale_explicit_imports(ManifoldNeuralODEs) ===
                 nothing
end
