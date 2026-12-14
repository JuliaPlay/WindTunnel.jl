function panel_controls(panel, re)
    play_section!(panel, 1, "Shapes")
    shapes = panel[2,1] = GridLayout()
    names = ["Cylinder", "Wing", "Julia dots", "Clear"]
    buttons = Dict(name => Button(shapes[cld(i,2), mod1(i,2)]; label=name,
                                  tellwidth=false) for (i,name) in enumerate(names))
    rowgap!(shapes, 5)
    colgap!(shapes, 5)
    modes = panel[3,1] = GridLayout()
    draw = Button(modes[1,1]; label="Draw", tellwidth=false)
    erase = Button(modes[1,2]; label="Erase", tellwidth=false)
    colgap!(modes, 5)
    brush = Slider(panel[5,1]; range=2:16, startvalue=6)
    Label(panel[4,1], lift(n -> "Brush  ·  $n cells", brush.value); halign=:left)
    play_section!(panel, 6, "Flow")
    reynolds = Slider(panel[8,1]; range=50:10:400, startvalue=re)
    Label(panel[7,1], lift(n -> "Reynolds number  ·  $n", reynolds.value); halign=:left)
    views = panel[9,1] = GridLayout()
    view = Toggle(views[1,2]; active=false)
    smoke = Toggle(views[2,2]; active=true)
    Label(views[1,1], lift(b -> b ? "View  ·  speed" : "View  ·  swirl", view.active); halign=:left)
    Label(views[2,1], "Smoke"; halign=:left)
    rowsize!(views, 1, Fixed(26))
    rowgap!(views, 6)
    colsize!(views, 1, Auto(false))
    caption = lift(view.active) do fast
        fast ? "Pale air moves fastest as it\nsqueezes past the shapes." :
               "Blue curls clockwise. Red curls\nthe other way."
    end
    Label(panel[10,1], caption; fontsize=14, color=PLAY.muted, halign=:left, justification=:left)
    rowgap!(panel, 7)
    rowgap!(panel, 2, 14)
    rowgap!(panel, 5, 19)
    rowgap!(panel, 9, 14)
    return (; buttons, draw, erase, brush, reynolds, view, smoke)
end

function connect_brush!(ax, stroke!)
    last = Ref{Union{Nothing,Point2f}}(nothing)
    dragging = Ref(false)
    on(events(ax).mousebutton; priority=10) do event
        if event.button == Mouse.left
            if event.action == Mouse.press && is_mouseinside(ax.scene)
                p = Point2f(mouseposition(ax.scene))
                stroke!(p, p)
                last[] = p
                dragging[] = true
                return Consume(true)
            elseif event.action == Mouse.release && dragging[]
                last[] = nothing
                dragging[] = false
                return Consume(true)
            end
        end
        return Consume(false)
    end
    on(events(ax).mouseposition; priority=10) do _
        dragging[] || return Consume(false)
        if is_mouseinside(ax.scene)
            p = Point2f(mouseposition(ax.scene))
            stroke!(something(last[], p), p)
            last[] = p
        else
            last[] = nothing
        end
        return Consume(true)
    end
end

"""
    build_explorer(; backend=CPU(), nx=400, ny=160, re=220, preset="Cylinder", size=(1200, 720))

Build the window without displaying it. Return `(; fig, state)`; the state holds the
tunnel and the controls. Call `WindTunnel.advance!(state)` once per frame.
"""
function build_explorer(; backend=CPU(), nx=400, ny=160, re=220, preset="Cylinder", size=(1200,720))
    re = clamp(re, 50, 400)
    with_theme(juliaplay_theme(accent=PLAY.blue)) do
        (; fig, ax, panel, status) = play_figure("WindTunnel",
            "Draw a shape and watch the air curl around it."; accent=PLAY.blue, size)
        colsize!(fig.layout, 2, Fixed(size[1] < 1000 ? 216 : 252))
        t = preset!(Tunnel(; nx, ny, re, backend), preset)
        controls = panel_controls(panel, re)
        limits!(ax, 0.5, nx+0.5, 0.5, ny+0.5)
        ax.leftspinevisible = ax.rightspinevisible = true
        ax.topspinevisible = ax.bottomspinevisible = true
        ax.leftspinecolor = ax.rightspinecolor = PLAY.grid
        ax.topspinecolor = ax.bottomspinecolor = PLAY.grid
        for interaction in (:rectanglezoom, :scrollzoom, :dragpan, :limitreset)
            deactivate_interaction!(ax, interaction)
        end
        field = Observable(vorticity(t))
        cmap = lift(b -> b ? play_colormap(PLAY.blue) : play_diverging(), controls.view.active)
        colorrange = lift(b -> b ? (0f0, 0.18f0) : (-0.009f0, 0.009f0), controls.view.active)
        image!(ax, 0.5..(nx+0.5), 0.5..(ny+0.5), field; colormap=cmap, colorrange, interpolate=true)
        mask = Observable(Array(t.solid))
        solidfield = lift(m -> Float32.(m), mask)
        image!(ax, 0.5..(nx+0.5), 0.5..(ny+0.5), solidfield; interpolate=false,
               colorrange=(0,1), colormap=[RGBAf(0,0,0,0), Makie.to_color(PLAY.red)])
        contour!(ax, 1:nx, 1:ny, solidfield; levels=[0.5], color=PLAY.light, linewidth=1)
        tracers = Smoke(nx, ny)
        points = Observable(Point2f.(tracers.x, tracers.y))
        scatter!(ax, points; color=(PLAY.light,0.40), markersize=1.6, strokewidth=0,
                 visible=controls.smoke.active)
        ax.xticklabelalign = (:center, :top)
        ax.xticklabelsvisible = true
        ax.xticklabelsize = 12
        ax.xticks = ([0.045nx, 0.95nx], ["Inlet   →", "Outlet   →"])

        rate = Ref(0.0)
        device = backend isa CPU ? "CPU, $(Threads.nthreads()) threads" : string(nameof(typeof(backend)))
        notice = Ref(0)
        function update_status!()
            if notice[] > 0
                notice[] -= 1
                status[] = "The flow blew up at Re $(round(Int,t.re)) and restarted. Try a lower Reynolds number."
                return
            end
            value = rate[] == 0 ? "ready" : "$(round(Int,rate[])) steps/s"
            status[] = "Re $(round(Int,t.re)) · $value · $device"
        end
        function refresh!(n=0)
            u, v = velocity(t)
            if !(all(isfinite, u) && all(isfinite, v))
                restart!(t)
                rate[] = 0.0
                notice[] = 90
                u, v = velocity(t)
            end
            field[] = controls.view.active[] ? hypot.(u,v) : curl(u,v,t.periodic)
            if controls.smoke.active[]
                advect!(tracers, u, v, mask[], n)
                points[] = Point2f.(tracers.x,tracers.y)
            end
            update_status!()
        end
        function frame!(n=12)
            elapsed = @elapsed step!(t, n)
            if n > 0
                measured = n / max(elapsed, eps())
                rate[] = rate[] == 0 ? measured : 0.85rate[] + 0.15measured
            end
            refresh!(n)
        end
        function highlight!(selected)
            for (name,button) in controls.buttons
                button.buttoncolor = name == selected ? (PLAY.blue,0.54) : PLAY.grid
            end
        end
        drawing = Ref(true)
        function setmode!(draw)
            drawing[] = draw
            controls.draw.buttoncolor = draw ? (PLAY.red,0.52) : PLAY.grid
            controls.erase.buttoncolor = draw ? PLAY.grid : (PLAY.red,0.52)
        end
        setmode!(true)
        highlight!(preset)
        for (name,button) in controls.buttons
            on(button.clicks) do _
                preset!(t, name)
                mask[] = Array(t.solid)
                highlight!(name)
                refresh!()
            end
        end
        on(_ -> setmode!(true), controls.draw.clicks)
        on(_ -> setmode!(false), controls.erase.clicks)
        on(_ -> refresh!(), controls.view.active)
        on(controls.reynolds.value) do value
            t.re = Float32(value)
            update_status!()
        end
        function stroke!(a, b)
            r = controls.brush.value[]
            count = max(1, ceil(Int, hypot((b-a)...)/r))
            for k in 1:count
                p = a + (b-a)*(k/count)
                paint!(t, p[1], p[2], r; solid=drawing[])
            end
            mask[] = Array(t.solid)
            highlight!(nothing)
            refresh!()
        end
        connect_brush!(ax, stroke!)
        update_status!()
        state = (; ax, tunnel=t, controls, status, field, mask, points, frame!, stroke!)
        return (; fig, state)
    end
end

"""
    advance!(state, n = 12)

Advance a window built by `build_explorer` by `n` solver steps and redraw it.
"""
advance!(state::NamedTuple, n=12) = state.frame!(n)

"""Open the live wind tunnel with the active interactive Makie backend. Close the window to stop."""
function explore(; backend=CPU())
    (; fig, state) = build_explorer(; backend)
    display(fig)
    while isopen(fig.scene)
        start = time_ns()
        advance!(state)
        sleep(max(0.001, 1/30 - (time_ns()-start)*1e-9))
    end
    return nothing
end

function demo_scene()
    (; fig, state) = build_explorer(; re=260, preset="Julia dots", size=(960,576))
    step!(state.tunnel, 8000)
    for _ in 1:120
        advance!(state, 30)
    end
    return (; fig, state)
end

"""
    demo(path = "demo.gif")

Record six seconds of the developed Julia dots wake at 20 frames per second.
"""
function demo(path="demo.gif")
    mkpath(dirname(abspath(path)))
    (; fig, state) = demo_scene()
    mktempdir() do dir
        for i in 1:120
            advance!(state, 24)
            save(joinpath(dir, "frame-$i.png"), fig; px_per_unit=1)
        end
        frames = joinpath(dir, "frame-%d.png")
        palette = "split[a][b];[a]palettegen=max_colors=96[p];[b][p]paletteuse=dither=none"
        run(`$(ffmpeg()) -loglevel error -y -framerate 20 -start_number 1 -i $frames
             -filter_complex $palette -loop 0 $path`)
    end
    return path
end
