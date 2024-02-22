module ManifoldNeuralODEsReverseDiffExt

import ManifoldNeuralODEs: __assert_type
import ReverseDiff: TrackedArray

Base.@assume_effects :total __assert_type(::Type{<:TrackedArray})=false

end
