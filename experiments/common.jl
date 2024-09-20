using Dates, Printf, LoggingExtras

logger = FormatLogger() do io, args
    printstyled(io, "["; color=:cyan, bold=true)
    printstyled(io, string(now()); color=:cyan, bold=true)
    printstyled(io, "] "; color=:cyan, bold=true)
    printstyled(io, "[", args._module, "] "; color=:blue, bold=true)

    color = if args.level == Logging.Info
        :green
    elseif args.level == Logging.Warn
        :yellow
    elseif args.level == Logging.Error
        :red
    else
        :light_black
    end
    printstyled(io, "[", args.level, "] "; color=color, bold=true)

    println(io, args.message)
end

global_logger(LevelOverrideLogger(Logging.Info, logger))
