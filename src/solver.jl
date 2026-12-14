const CX = (0, 1, 0, -1, 0, 1, -1, -1, 1)
const CY = (0, 0, 1, 0, -1, 1, 1, -1, -1)
const OPP = (1, 4, 5, 2, 3, 8, 9, 6, 7)
const WEIGHT = (4f0/9, 1f0/9, 1f0/9, 1f0/9, 1f0/9, 1f0/36, 1f0/36, 1f0/36, 1f0/36)
const U = 0.1f0
const DIAMETER = 30

@inline function equilibrium(i, rho, u, v)
    cu = CX[i] * u + CY[i] * v
    return WEIGHT[i] * rho * (1f0 + 3f0 * cu + 4.5f0 * cu^2 - 1.5f0 * (u^2 + v^2))
end

@inline function moments(f)
    rho = sum(f)
    u = ((f[2] - f[4]) + (f[6] - f[8]) + (f[9] - f[7])) / rho
    v = ((f[3] - f[5]) + (f[6] - f[8]) + (f[7] - f[9])) / rho
    return rho, u, v
end

"""
    Tunnel(; nx=400, ny=160, re=220, backend=CPU(), periodic=false, ramp=true)

Allocate an empty D2Q9 wind tunnel on the chosen KernelAbstractions backend.
The inlet reaches 0.1 lattice cells per step after 300 steps. With `ramp=false`
the whole box starts at that speed. Set `periodic=true` to close the inlet and
outlet and wrap the flow around both axes.
"""
mutable struct Tunnel{B,A,M,V}
    backend::B
    f::A
    next::A
    solid::M
    field::V
    re::Float32
    steps::Int
    periodic::Bool
    ramp::Bool
end

function Tunnel(; nx=400, ny=160, re=220, backend=CPU(), periodic=false, ramp=true)
    nx >= 4 && ny >= 4 || throw(ArgumentError("each dimension needs at least four cells"))
    50 <= re <= 600 || throw(ArgumentError("Reynolds number must be between 50 and 600"))
    alloc(T, dims...) = KernelAbstractions.allocate(backend, T, dims)
    t = Tunnel(backend, alloc(Float32, nx, ny, 9), alloc(Float32, nx, ny, 9),
               alloc(Bool, nx, ny), alloc(Float32, nx, ny, 2), Float32(re), 0, periodic, ramp)
    return clear!(t)
end

@kernel function initialize!(f, dest, @Const(mask), u)
    x, y = @index(Global, NTuple)
    @inbounds for i in 1:9
        value = equilibrium(i, 1f0, mask[x,y] ? 0f0 : u, 0f0)
        f[x,y,i] = value
        dest[x,y,i] = value
    end
end

function restart!(t)
    t.steps = 0
    u = t.ramp ? 0f0 : U
    initialize!(t.backend)(t.f, t.next, t.solid, u; ndrange=size(t.solid))
    KernelAbstractions.synchronize(t.backend)
    return t
end

"""Remove every obstacle and restart the flow."""
function clear!(t::Tunnel)
    fill!(t.solid, false)
    return restart!(t)
end

@inline wrap_neighbor(x, n) = x < 1 ? n : (x > n ? 1 : x)

@inline function incoming(f, mask, x, y, nx, ny, i)
    sx = wrap_neighbor(x - CX[i], nx)
    sy = wrap_neighbor(y - CY[i], ny)
    @inbounds return mask[sx,sy] ? f[x,y,OPP[i]] : f[sx,sy,i]
end

@inline function update_cell!(dest, f, mask, x, y, omega, inlet, periodic)
    nx, ny = size(mask)
    # Evaluate the last interior column twice to copy its new outlet values.
    sx = !periodic && x == nx ? nx - 1 : x
    blocked = @inbounds mask[x,y] || mask[sx,y]
    @inbounds if blocked || (!periodic && x == 1)
        u = blocked ? 0f0 : inlet
        for i in 1:9
            dest[x,y,i] = equilibrium(i, 1f0, u, 0f0)
        end
    else
        populations = ntuple(i -> incoming(f, mask, sx, y, nx, ny, i), Val(9))
        rho, u, v = moments(populations)
        for i in 1:9
            fi = populations[i]
            dest[x,y,i] = fi + omega * (equilibrium(i, rho, u, v) - fi)
        end
    end
    return nothing
end

@kernel function collide_stream!(dest, @Const(f), @Const(mask), omega, inlet, periodic)
    x, y = @index(Global, NTuple)
    update_cell!(dest, f, mask, x, y, omega, inlet, periodic)
end

"""Advance the lattice by `n` time steps (one by default) and wait for the backend."""
function step!(t::Tunnel, n::Integer=1)
    n >= 0 || throw(ArgumentError("step count must be nonnegative"))
    omega = inv(0.5f0 + 3f0 * U * DIAMETER / t.re)
    kernel = collide_stream!(t.backend)
    for _ in 1:n
        t.steps += 1
        inlet = t.ramp ? U * min(1f0, t.steps / 300f0) : U
        kernel(t.next, t.f, t.solid, omega, inlet, t.periodic; ndrange=size(t.solid))
        t.f, t.next = t.next, t.f
    end
    KernelAbstractions.synchronize(t.backend)
    return t
end

@kernel function brush!(f, dest, mask, bx, by, radius, solid)
    x, y = @index(Global, NTuple)
    @inbounds if (x - bx)^2 + (y - by)^2 <= radius^2
        mask[x,y] = solid
        for i in 1:9
            f[x,y,i] = WEIGHT[i]
            dest[x,y,i] = WEIGHT[i]
        end
    end
end

"""Paint a disk of radius `r` at lattice coordinates `(x,y)`. Use `solid=false` to erase it.
Both buffers in the disk are reset to unit density and zero velocity."""
function paint!(t::Tunnel, x, y, r; solid=true)
    r >= 0 || throw(ArgumentError("brush radius must be nonnegative"))
    brush!(t.backend)(t.f, t.next, t.solid, Float32(x), Float32(y), Float32(r), solid;
                      ndrange=size(t.solid))
    KernelAbstractions.synchronize(t.backend)
    return t
end

@inline function measure_cell!(field, f, mask, x, y)
    @inbounds begin
        populations = ntuple(i -> f[x,y,i], Val(9))
        _, u, v = moments(populations)
        field[x,y,1] = mask[x,y] ? 0f0 : u
        field[x,y,2] = mask[x,y] ? 0f0 : v
    end
end

@kernel function measure!(field, @Const(f), @Const(mask))
    x, y = @index(Global, NTuple)
    measure_cell!(field, f, mask, x, y)
end

"""Return the horizontal and vertical velocity components as two host matrices."""
function velocity(t::Tunnel)
    measure!(t.backend)(t.field, t.f, t.solid; ndrange=size(t.solid))
    KernelAbstractions.synchronize(t.backend)
    host = Array(t.field)
    return host[:,:,1], host[:,:,2]
end

"""Return the local air speed as a host matrix, in cells per step."""
speed(t::Tunnel) = hypot.(velocity(t)...)

function curl(u, v, periodic)
    nx, ny = size(u)
    out = similar(u)
    @inbounds for y in 1:ny, x in 1:nx
        left = periodic ? wrap_neighbor(x-1, nx) : max(x-1, 1)
        right = periodic ? wrap_neighbor(x+1, nx) : min(x+1, nx)
        dx = !periodic && (x == 1 || x == nx) ? 1f0 : 0.5f0
        out[x,y] = dx * (v[right,y] - v[left,y]) -
                   0.5f0 * (u[x,wrap_neighbor(y+1,ny)] - u[x,wrap_neighbor(y-1,ny)])
    end
    return out
end

"""Return the signed curl of the velocity as a host matrix, in inverse time steps."""
vorticity(t::Tunnel) = curl(velocity(t)..., t.periodic)

function in_wing(x, y, chord, angle)
    s, c = sincosd(angle)
    a = (c*x - s*y) / chord + 0.25
    0 <= a <= 1 || return false
    thickness = 0.6 * (0.2969sqrt(a) - 0.1260a - 0.3516a^2 + 0.2843a^3 - 0.1036a^4)
    return abs(s*x + c*y) <= chord * thickness
end

function preset!(t::Tunnel, name; angle=12)
    name == "Clear" && return clear!(t)
    name in ("Cylinder", "Wing", "Julia dots") || throw(ArgumentError("unknown shape: $name"))
    nx, ny = size(t.solid)
    d = min(DIAMETER, ny/3, nx/7)
    mask = Matrix{Bool}(undef, nx, ny)
    for j in 1:ny, i in 1:nx
        x, y = i - 0.22nx, j - (ny/2 + 0.28)
        mask[i,j] = if name == "Cylinder"
            x^2 + y^2 <= (d/2)^2
        elseif name == "Wing"
            in_wing(x, y, 3d, angle)
        else
            r = 0.43d
            (x^2 + (y-0.72d)^2 <= r^2 ||
             (abs(x)-0.65d)^2 + (y+0.41d)^2 <= r^2)
        end
    end
    copyto!(t.solid, mask)
    return restart!(t)
end

struct Smoke
    x::Vector{Float32}
    y::Vector{Float32}
    rng::Xoshiro
end

function inlet_height(rng, ny)
    return 1f0 + mod((rand(rng, 0:19) + 0.5f0 + 0.12f0 * randn(rng, Float32)) * ny/20f0, ny)
end

function Smoke(nx, ny; count=2400)
    rng = Xoshiro(29)
    return Smoke(min.(prevfloat(Float32(nx)), 1 .+ (nx-1) .* rand(rng, Float32, count)),
                 [inlet_height(rng, ny) for _ in 1:count], rng)
end

@inline function interpolate(a, x, y, i, j, jj)
    lo = a[i,j] + x * (a[i+1,j] - a[i,j])
    hi = a[i,jj] + x * (a[i+1,jj] - a[i,jj])
    return lo + y * (hi - lo)
end

function advect!(s::Smoke, u, v, mask, n)
    nx, ny = size(u)
    # Substeps keep tracers from jumping through a thin wing between frames.
    for first in 1:4:n
        dt = Float32(min(4, n-first+1))
        @inbounds for k in eachindex(s.x)
            x, y = s.x[k], s.y[k]
            i, j = floor(Int, x), min(ny, floor(Int, y))
            jj = wrap_neighbor(j+1, ny)
            a, b = x-i, y-j
            x += dt * interpolate(u, a, b, i, j, jj)
            y = 1f0 + mod(y - 1f0 + dt * interpolate(v, a, b, i, j, jj), ny)
            if !(1 <= x < nx) || mask[round(Int,x), wrap_neighbor(round(Int,y), ny)]
                x, y = 1f0, inlet_height(s.rng, ny)
            end
            s.x[k], s.y[k] = x, y
        end
    end
    return s
end
