using ADTypes, ForwardDiff, ManifoldNeuralODEs, Zygote

function simple_batched_function(x::AbstractMatrix)
    return mapreduce(
        x -> sum(abs2, x) .* (x .^ 2), hcat, eachcol(x); init=similar(x, size(x, 1), 0))
end

function simple_batched_function_non_square(x::AbstractMatrix)
    return mapreduce(x -> sum(abs2, x) .* vcat(x, x), hcat,
        eachcol(x); init=similar(x, size(x, 1) * 2, 0))
end

x = rand(3, 128)

ForwardDiff.jacobian(simple_batched_function, x)
ForwardDiff.jacobian(simple_batched_function_non_square, x)

ManifoldNeuralODEs.batched_jacobian(AutoForwardDiff(), simple_batched_function, x)
ManifoldNeuralODEs.batched_jacobian(
    AutoForwardDiff(; chunksize=3), simple_batched_function, x)
ManifoldNeuralODEs.batched_jacobian(
    AutoForwardDiff(; chunksize=3), simple_batched_function_non_square, x)

@benchmark ForwardDiff.jacobian($simple_batched_function, $x)
@benchmark ManifoldNeuralODEs.batched_jacobian(
    AutoForwardDiff(), simple_batched_function, x)
@benchmark ManifoldNeuralODEs.batched_jacobian(
    AutoForwardDiff(; chunksize=3), simple_batched_function, x)

Zygote.gradient(sum ∘ Base.Fix1(ForwardDiff.jacobian, simple_batched_function), x)[1]

_f = x -> ManifoldNeuralODEs.batched_jacobian(AutoForwardDiff(), simple_batched_function, x)

Zygote.gradient(sum ∘ _f, x)[1]

@benchmark Zygote.gradient(
    sum ∘ Base.Fix1(ForwardDiff.jacobian, simple_batched_function), x)[1]
@benchmark Zygote.gradient(sum ∘ _f, x)[1]

Zygote.gradient(sum ∘ _f, x)[1]
