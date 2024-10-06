using OnlineStats

function get_sensible_estimator(f::F, os) where {F}
    val = f(OnlineStats.value(os))
    isnan(val) && return 0.0
    return val
end
