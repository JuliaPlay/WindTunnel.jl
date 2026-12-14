![Three red Julia dots in a wind tunnel, with smoke curling into blue and red swirls behind them](assets/demo.gif)

Draw a shape in a little wind tunnel and watch the air find its way around it.

## Try it

```julia
]add https://github.com/JuliaPlay/WindTunnel.jl GLMakie
using GLMakie, WindTunnel
explore()
```

## What you're seeing

Air enters from the left. Drag to draw a red obstacle, or pick one of the shapes on the right. In the swirl view, blue air turns clockwise and red air turns the other way. Watch just behind a cylinder and you can see curls peel off one side, then the other. Turn on smoke to follow individual specks of air, or switch to speed to see where the air squeezes past fastest.

## How it works

Each cell keeps nine numbers. They tell us how much air is resting or travelling in each of eight compass directions. Each step gathers air from the neighbouring cells, bounces it back halfway along any link that hits a solid, and relaxes the nine numbers toward a local equilibrium. Two Float32 buffers trade places after each step. This is the D2Q9 lattice Boltzmann method with a BGK collision rule.

The inlet ramps up to $U=0.1$ cells per step. The outlet copies its neighbour and the top and bottom wrap around. The Reynolds slider changes viscosity through $\nu=UD/\mathrm{Re}$, with a reference diameter of 30 cells and a relaxation time of $\tau=0.5+3\nu$. The smoke samples the velocity between four nearby cells and re-enters at the inlet when it leaves.

The wing is a NACA 0012 airfoil. To try a different angle in degrees, start with `t = Tunnel()` and call `WindTunnel.preset!(t, "Wing"; angle=8)`. Advance it with `step!(t, 1000)` and read the field with `vorticity(t)`.

The CPU is the default, and the live window advances 12 steps per frame. The Reynolds slider stops at 400, because above that thin shapes can make the flow blow up, and very rarely even below it. If that happens, the window restarts the flow and says so.

The same kernels run on a GPU. With Metal.jl on an Apple M5 laptop, the bare 400 × 160 solver ran at 46,571 steps per second against 3,331 on four CPU threads in the same session, and its vorticity matched the CPU run exactly. KernelAbstractions also has CUDA and AMD backends, but only Metal has been tried so far.

```julia
using GLMakie, Metal, WindTunnel
explore(backend = MetalBackend())
```

## Built with

- KernelAbstractions.jl runs the fluid kernels on the selected backend. [KernelAbstractions.jl](https://juliagpu.github.io/KernelAbstractions.jl/stable/)
- Makie.jl draws the field and connects the mouse and sliders. GLMakie opens the live window and CairoMakie renders the demo and test images. [Makie.jl](https://docs.makie.org/)
- FFMPEG_jll supplies the encoder that packs the frames into a 96-colour GIF. [FFmpeg](https://ffmpeg.org/)

## Play with the code

- Add up the momentum that bounces off an obstacle to show its lift and drag.
- Add a car profile to the presets and see how its roof changes the wake.
- Add a temperature field and let warm air rise in plumes.

Find a small change to try among the [good first issues](https://github.com/JuliaPlay/WindTunnel.jl/labels/good%20first%20issue).

## Where to go next

- [WaterLily.jl](https://github.com/WaterLily-jl/WaterLily.jl) is a fast, serious incompressible flow solver with moving bodies.
- [Oceananigans.jl](https://github.com/CliMA/Oceananigans.jl) simulates fluids from lab tanks to the ocean, on CPUs and GPUs.
- [Trixi.jl](https://github.com/trixi-framework/Trixi.jl) solves compressible flow and other hyperbolic equations with high-order methods.
