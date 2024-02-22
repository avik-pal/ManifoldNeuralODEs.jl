# Differentiating the batched Jacobian code in ManifoldNeuralODEs.jl
using ADTypes, BenchmarkTools, BlockDiagonals, ForwardDiff, ManifoldNeuralODEs, ReverseDiff,
      Zygote

function simple_batched_function(x::AbstractMatrix)
    return mapreduce(
        x -> sum(abs2, x) .* (x .^ 2), hcat, eachcol(x); init=similar(x, size(x, 1), 0))
end

function compiled_reversediff_tape(f::F, x) where {F}
    return ReverseDiff.compile(ReverseDiff.GradientTape(f, x))
end

x = rand(3, 128)

𝒥_fd = ForwardDiff.jacobian(simple_batched_function, x)
𝒥_bfd = BlockDiagonal(collect(eachslice(
    ManifoldNeuralODEs.batched_jacobian(
        AutoForwardDiff(; chunksize=3), simple_batched_function, x);
    dims=3)))

@assert 𝒥_fd ≈ 𝒥_bfd

@btime ForwardDiff.jacobian($simple_batched_function, $x); # 13.387 ms (19170 allocations: 81.70 MiB)
@btime ManifoldNeuralODEs.batched_jacobian(
    $AutoForwardDiff(; chunksize=3), $simple_batched_function, $x); # 157.441 μs (531 allocations: 869.08 KiB)

# Differentiate the batched Jacobian code
_f_fdiff = sum ∘ Base.Fix1(ForwardDiff.jacobian, simple_batched_function)
_f_bfdiff = x -> sum(ManifoldNeuralODEs.batched_jacobian(
    AutoForwardDiff(), simple_batched_function, x))

gs_fdiff_fdiff = ForwardDiff.gradient(_f_fdiff, x)
gs_fdiff_fbdiff = ForwardDiff.gradient(_f_bfdiff, x)
gs_zygote_fdiff = first(Zygote.gradient(_f_fdiff, x))
gs_zygote_fbdiff = first(Zygote.gradient(_f_bfdiff, x))

rdiff_tape = compiled_reversediff_tape(_f_bfdiff, x)
gs_rdiff_fbdiff = ReverseDiff.gradient!(rdiff_tape, x)

@assert gs_fdiff_fdiff ≈
        gs_fdiff_fbdiff ≈
        gs_zygote_fdiff ≈
        gs_zygote_fbdiff ≈
        gs_rdiff_fbdiff

@btime ForwardDiff.gradient($(_f_fdiff), $x); # 5.616 s (662881 allocations: 32.94 GiB)
@btime ForwardDiff.gradient($(_f_bfdiff), $x); # 57.436 ms (21249 allocations: 342.14 MiB)
@btime Zygote.gradient($(_f_fdiff), $x); # 6.350 s (663181 allocations: 33.82 GiB)
@btime Zygote.gradient($(_f_bfdiff), $x); # 537.532 μs (668 allocations: 3.41 MiB)
@btime ReverseDiff.gradient!($(rdiff_tape), $x); # 610.724 μs (1 allocation: 3.12 KiB)
