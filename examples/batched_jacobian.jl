# Differentiating the batched Jacobian code in ManifoldNeuralODEs.jl
using ADTypes, BenchmarkTools, BlockDiagonals, ComponentArrays, FastClosures, ForwardDiff,
      ManifoldNeuralODEs, ReverseDiff, Zygote

# function Base.hcat(x::AbstractMatrix{<:Number}, y::ReverseDiff.TrackedArray{V, D, 1} where {V, D})
#     return ReverseDiff.track(hcat, x, y)
# end

function simple_batched_function(x::AbstractMatrix, p)
    return mapreduce(x -> sum(abs2, x) .* (x .^ 2) .* sum(abs2, p),
        hcat, eachcol(x); init=similar(x, size(x, 1), 0))
end

function simple_batched_function(x_and_p::ComponentArray)
    return simple_batched_function(x_and_p.x, x_and_p.p)
end

function forwarddiff_jacobian(f::F, x, p) where {F}
    _f = Base.Fix2(f, p)
    return ForwardDiff.jacobian(_f, x)
end

function forwarddiff_gradient(f::F, x, p) where {F}
    gs_x = ForwardDiff.gradient(Base.Fix2(f, p), x)
    gs_p = ForwardDiff.gradient(Base.Fix1(f, x), p)
    return gs_x, gs_p
end

# function compiled_reversediff_tape(f::F, x, p) where {F}
#     return ReverseDiff.compile(ReverseDiff.GradientTape(f, (x, p)))
# end

x = rand(256, 128)
p = rand(256)

x_and_p = ComponentArray(; x, p)

𝒥_fd = forwarddiff_jacobian(simple_batched_function, x, p)
𝒥_bfd = BlockDiagonal(collect(eachslice(
    ManifoldNeuralODEs.batched_jacobian(
        AutoForwardDiff(; chunksize=3), simple_batched_function, x, p);
    dims=3)))

@assert 𝒥_fd ≈ 𝒥_bfd

@btime forwarddiff_jacobian($simple_batched_function, $x, $p); # 13.786 ms (19172 allocations: 81.70 MiB)
@btime ManifoldNeuralODEs.batched_jacobian(
    $AutoForwardDiff(; chunksize=3), $simple_batched_function, $x, $p); # 168.451 μs (531 allocations: 869.08 KiB)

# Differentiate the batched Jacobian code
_f_fdiff = @closure (x, p) -> sum(forwarddiff_jacobian(simple_batched_function, x, p))
_f_fdiff2 = @closure (xp) -> sum(forwarddiff_jacobian(simple_batched_function, xp.x, xp.p))
_f_bfdiff = @closure (x, p) -> sum(ManifoldNeuralODEs.batched_jacobian(
    AutoForwardDiff(), simple_batched_function, x, p))

gs_fdiff_fdiff = forwarddiff_gradient(_f_fdiff, x, p)
gs_fdiff_fbdiff = forwarddiff_gradient(_f_bfdiff, x, p)
gs_zygote_fdiff = Zygote.gradient(_f_fdiff2, x_and_p)  # Incorrect answer due to Zygote overriding the ForwardDiff.jacobian behavior
gs_zygote_fbdiff = Zygote.gradient(_f_bfdiff, x, p)

# rdiff_tape = compiled_reversediff_tape(_f_bfdiff, x, p)
# gs_rdiff_fbdiff = ReverseDiff.gradient!(rdiff_tape, x)

@btime forwarddiff_gradient($(_f_fdiff), $x, $p);  # 9.120 s (1118553 allocations: 55.57 GiB)
@btime forwarddiff_gradient($(_f_bfdiff), $x, $p); # 91.858 ms (35799 allocations: 570.40 MiB)
# @btime Zygote.gradient($(_f_fdiff), $x, $p);
@btime Zygote.gradient($(_f_bfdiff), $x, $p);      # 40.034 ms (23331 allocations: 252.29 MiB)
# @btime ReverseDiff.gradient!($(rdiff_tape), $x);
