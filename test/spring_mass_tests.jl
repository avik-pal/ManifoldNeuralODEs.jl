@testsetup module SpringMassTestDynamics

using IterTools

t = range(0.0f0, 1.0f0; length=1024)
π_32 = Float32(π)
q_t = reshape(sin.(2π_32 * t), 1, :)
p_t = reshape(cos.(2π_32 * t), 1, :)
dqdt = 2π_32 .* p_t
dpdt = -2π_32 .* q_t

data = vcat(q_t, p_t)
target = vcat(dqdt, dpdt)

B = 256
NEPOCHS = 1000

dataloader = ncycle(
    ((selectdim(data, 2, ((i - 1) * B + 1):(min(i * B, size(data, 2)))),
         selectdim(target, 2, ((i - 1) * B + 1):(min(i * B, size(data, 2)))))
    for i in 1:(size(data, 2) ÷ B)),
    NEPOCHS)

export dataloader

end

@testitem "Hamiltonian NN" setup=[SpringMassTestDynamics] begin
    using ADTypes, ComponentArrays, FastClosures, Lux, Optimization, OptimizationOptimisers,
          Random, SciMLBase, SciMLSensitivity

    for gradient_ad in (AutoZygote(), AutoForwardDiff())
        hnn = HamiltonianNN(Chain(Dense(2 => 64, relu), Dense(64 => 1)), gradient_ad)
        ps, st = Lux.setup(Xoshiro(0), hnn)
        ps = ComponentArray(ps)

        opt = Adam(1.0e-2)

        loss_function = @closure (ps, data, target) -> begin
            pred, st_ = hnn(data, ps, st)
            return sum(abs2, pred .- target) / length(pred), pred
        end

        i = Ref(1)
        callback = @closure (ps, loss, pred) -> begin
            i[] % 1000 == 1 && println("Iteration: $(i[]) |  HamiltonianNN Loss: $(loss)")
            i[] += 1
            return false
        end

        _f = @closure (ps, _, data, target) -> loss_function(ps, data, target)
        opt_func = OptimizationFunction(_f, AutoZygote())
        opt_prob = OptimizationProblem(opt_func, ps)

        time_start = time()
        res = solve(opt_prob, opt, dataloader; callback, maxtime=100)
        total_time[] = time() - time_start

        @info "HamiltonianNN with $(gradient_ad) took $(total_time[]/i[]) seconds per \
               iteration."
    end
end
