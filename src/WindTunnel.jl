module WindTunnel

using FFMPEG_jll: ffmpeg
using KernelAbstractions
using Makie
using Random

export explore, demo, build_explorer, Tunnel, step!, paint!, clear!, velocity, vorticity, speed

include("theme.jl")
include("solver.jl")
include("window.jl")

end
