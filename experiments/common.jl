using OnlineStats, ProgressTables, CSV, DataFrames, Printf, ComponentArrays

function get_sensible_estimator(f::F, os) where {F}
    val = f(OnlineStats.value(os))
    isnan(val) && return 0.0
    return val
end

struct ProgressTableWithCSVLogging
    progress_table::ProgressTable
    csv_file::String
    dataframe::DataFrame
end

function ProgressTableWithCSVLogging(;
        header,
        log_dir::String,
        kwargs...
)
    progress_table = ProgressTable(; header, kwargs...)
    csv_file = joinpath(log_dir, "results.csv")
    dataframe = DataFrame(Dict(h => [] for h in header))
    return ProgressTableWithCSVLogging(progress_table, csv_file, dataframe)
end

function print_header(progress_table::ProgressTableWithCSVLogging)
    initialize(progress_table.progress_table)
end

function add_data_row(progress_table::ProgressTableWithCSVLogging, row)
    next(progress_table.progress_table, row)
    flush(stdout)
    push!(progress_table.dataframe, row)
end

function terminate_run(progress_table::ProgressTableWithCSVLogging, write_csv=false)
    finalize(progress_table.progress_table)
    if write_csv
        @printf "Writing results to %s\n" progress_table.csv_file
        CSV.write(progress_table.csv_file, progress_table.dataframe)
    end
end
