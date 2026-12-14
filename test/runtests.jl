using Test
using CairoMakie
using WindTunnel
import KernelAbstractions as KA

@testset "WindTunnel" begin
    @testset "Uniform wind" begin
        t = Tunnel(; nx=96, ny=48, ramp=false)
        @test KA.get_backend(t.f) == KA.CPU()
        @test eltype(t.f) == Float32
        step!(t, 250)
        u, v = velocity(t)
        @test maximum(abs, u .- WindTunnel.U) < 2f-6
        @test maximum(abs, v) < 2f-6
        @test maximum(abs, vorticity(t)) < 2f-6
        @test maximum(abs, speed(t) .- WindTunnel.U) < 2f-6
        @test t.f[end,:,:] == t.f[end-1,:,:]
        @test t.steps == 250
        t = Tunnel(; nx=64, ny=32)
        @test maximum(speed(t)) == 0
        step!(t, 150)
        @test velocity(t)[1][1,16] ≈ 0.05f0 atol=1f-6
    end

    @testset "Smoke follows the flow" begin
        smoke = WindTunnel.Smoke(8, 6; count=3)
        smoke.x .= (3.5f0, 7.99f0, 5f0)
        smoke.y .= (2.25f0, 3f0, 3f0)
        u = [0.01f0*i*j for i in 1:8, j in 1:6]
        mask = falses(8,6)
        mask[5,3] = true
        WindTunnel.advect!(smoke, u, zero(u), mask, 1)
        @test smoke.x[1] ≈ 3.5f0 + 0.01f0 * 3.5f0 * 2.25f0
        @test smoke.y[1] == 2.25f0
        @test smoke.x[2:3] == [1,1]
        @test all(y -> 1 <= y < 7, smoke.y)
    end

    @testset "Mass in a periodic box" begin
        t = Tunnel(; nx=64, ny=40, periodic=true, ramp=false)
        paint!(t, 22, 18, 5)
        for j in axes(t.f,2), i in axes(t.f,1)
            t.solid[i,j] && continue
            rho = 1f0 + 0.03f0 * sinpi(2f0*i/64) * cospi(2f0*j/40)
            t.f[i,j,:] .*= rho
        end
        mass() = sum(sum(Float64, t.f[:,:,q][.!t.solid]) for q in 1:9)
        initial = mass()
        step!(t, 420)
        @test mass() ≈ initial rtol=3e-5
        u, v = velocity(t)
        @test all(iszero, u[t.solid])
        @test all(iszero, v[t.solid])
        paint!(t, 22, 18, 3; solid=false)
        @test !t.solid[22,18]
        @test t.f[22,18,:] == t.next[22,18,:] == collect(WindTunnel.WEIGHT)
        clear!(t)
        @test !any(t.solid)
    end

    @testset "Cylinder wake" begin
        t = Tunnel(; re=150)
        WindTunnel.preset!(t, "Cylinder")
        step!(t, 8000)
        signs = Int[]
        for _ in 1:36
            step!(t, 200)
            crossflow = velocity(t)[2][150,80]
            abs(crossflow) > 0.002f0 && push!(signs, sign(crossflow))
        end
        @test all(isfinite, speed(t))
        @test count(!iszero, diff(signs)) >= 3
    end

    @testset "Presets" begin
        t = Tunnel(; nx=180, ny=80, re=600)
        for name in ("Cylinder", "Wing", "Julia dots")
            WindTunnel.preset!(t, name)
            @test any(t.solid)
            step!(t, 2400)
            s = speed(t)
            @test 0.1 < maximum(s) < 0.4
            @test all(iszero, s[t.solid])
        end
        WindTunnel.preset!(t, "Wing"; angle=0)
        level = copy(t.solid)
        WindTunnel.preset!(t, "Wing"; angle=18)
        @test t.solid != level
    end

    @testset "Explorer" begin
        CairoMakie.activate!(; px_per_unit=1)
        (; fig, state) = build_explorer(; nx=120, ny=60, size=(960,576), backend=KA.CPU())
        (; ax, controls, tunnel) = state
        @test fig isa Figure
        for name in ("Wing", "Julia dots", "Clear")
            controls.buttons[name].clicks[] += 1
            @test any(tunnel.solid) == (name != "Clear")
        end
        mktempdir() do dir
            path = joinpath(dir, "window.png")
            save(path, fig; px_per_unit=1)
            rect = Makie.viewport(ax.scene)[]
            pixel(x,y) = Tuple(minimum(rect) .+ Makie.widths(rect) .* ((x-0.5)/120, (y-0.5)/60))
            ev = events(fig)
            ev.mouseposition[] = pixel(35,30)
            ev.mousebutton[] = Makie.MouseButtonEvent(Mouse.left, Mouse.press)
            ev.mouseposition[] = pixel(58,30)
            ev.mousebutton[] = Makie.MouseButtonEvent(Mouse.left, Mouse.release)
            @test all(tunnel.solid[35:58,30])
            controls.erase.clicks[] += 1
            ev.mouseposition[] = pixel(47,30)
            ev.mousebutton[] = Makie.MouseButtonEvent(Mouse.left, Mouse.press)
            ev.mousebutton[] = Makie.MouseButtonEvent(Mouse.left, Mouse.release)
            @test !tunnel.solid[47,30]
            @test tunnel.solid[35,30]
            controls.draw.clicks[] += 1
            controls.buttons["Julia dots"].clicks[] += 1
            Makie.set_close_to!(controls.reynolds, 320)
            @test tunnel.re == 320
            controls.smoke.active[] = false
            points = copy(state.points[])
            controls.view.active[] = true
            WindTunnel.advance!(state, 40)
            @test state.points[] == points
            @test state.field[] ≈ speed(tunnel)
            controls.view.active[] = false
            controls.smoke.active[] = true
            WindTunnel.advance!(state)
            @test state.points[] != points
            @test state.field[] ≈ vorticity(tunnel)
            @test tunnel.steps == 52
            @test occursin("steps/s", state.status[])
            @test maximum(controls.reynolds.range[]) == 400
            tunnel.f .= NaN32
            WindTunnel.advance!(state, 1)
            @test all(isfinite, state.field[])
            @test occursin("restarted", state.status[])
            save(path, fig; px_per_unit=1)
            @test filesize(path) > 1024
            @test read(path)[1:8] == UInt8[0x89,0x50,0x4e,0x47,0x0d,0x0a,0x1a,0x0a]
        end
    end
end
