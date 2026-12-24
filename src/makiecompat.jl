# The editor runs on two versions of Makie: 0.25, developed on `sd/breaking-gui`,
# and the branch RayMakie is developed on, `sd/lava-refactor`. What only the latter
# has, or what 0.25 calls differently, is here under one name for both.

if !isdefined(Makie, :ScrollArea)
    const ScrollArea = Makie.Subfigure
    "Delete a layout with every block in it."
    droplayout!(layout::GridLayout) = Makie.clear!(layout)
else
    "Delete a layout with every block in it."
    droplayout!(layout::GridLayout) = delete!(layout)
end

if isdefined(Makie, :SceneSpec)
    const SceneSpec = Makie.SceneSpec
else
    """
        SceneSpec(; plots = Makie.PlotSpec[], kw...)

    A whole scene as data: its plots, and the keywords its `Scene` is built with
    (`camera`, `lights`, `backgroundcolor`, `size`). It is a root, with no figure
    and no layout around it.

    ```julia
    SceneSpec(; camera = cam3d!, plots = [Makie.SpecApi.Mesh(m; label = "ball")])
    ```
    """
    struct SceneSpec
        kwargs::Dict{Symbol, Any}
        plots::Vector{Makie.PlotSpec}
        SceneSpec(; plots = Makie.PlotSpec[], kw...) = new(Dict{Symbol, Any}(kw), plots)
    end

    function Makie.Scene(spec::SceneSpec; kw...)
        scene = Makie.Scene(; spec.kwargs..., kw...)
        Makie.plotlist!(scene, spec.plots)
        return scene
    end
end

if !isdefined(Makie, :findplot)
    """
        findplot(scene_or_plot, name) -> Plot

    The plot called `name` (see [`nameplots!`](@ref)), searched through child
    scenes and the plots a recipe is made of, or `nothing`.
    """
    function findplot(scene::Makie.Scene, name::Symbol)
        for part in Iterators.flatten((scene.plots, scene.children))
            found = findplot(part, name)
            found === nothing || return found
        end
        return nothing
    end
    function findplot(plot::Makie.Plot, name::Symbol)
        plotname(plot) === name && return plot
        for part in plot.plots
            found = findplot(part, name)
            found === nothing || return found
        end
        return nothing
    end
end

"The name a plot goes by, or `nothing` if it has none."
plotname(plot::Makie.Plot) = Makie.to_value(get(plot.attributes, :name, nothing))

"""
    nameplots!(scene) -> scene

Give every plot of `scene` and its child scenes, and every plot in a plot list there,
the name its keyframes are saved under: its `label`, else its type (`scatter`),
with a number where that is taken. On the RayMakie branch a scene can also set
`name` itself; those names stay.
"""
function nameplots!(scene::Makie.Scene)
    plots = reduce(vcat, (plot isa Makie.PlotList ? plot.plots : [plot] for plot in scene.plots);
                   init = Makie.Plot[])
    taken = Set{Any}(Iterators.map(plotname, plots))
    for plot in plots
        given = plotname(plot)
        given in (nothing, :automatic) || continue
        label = Makie.to_value(get(plot.attributes, :label, nothing))
        base = label isa AbstractString && !isempty(label) ? Symbol(label) : Makie.plotkey(typeof(plot))
        name = first(n for n in Iterators.flatten(((base,), (Symbol(base, :_, k) for k in Iterators.countfrom(2))))
                     if n ∉ taken)
        push!(taken, name)
        given === nothing ? Makie.add_input!(plot.attributes, :name, name) : Makie.update!(plot; name)
    end
    foreach(nameplots!, scene.children)
    return scene
end

"What holds the listeners of a scene or block until it is emptied or deleted: `push!` and `append!` take them."
listeners(block::Makie.Block) = listeners(block.blockscene)
if hasfield(Makie.Scene, :lifetime)
    listeners(scene::Makie.Scene) = scene.lifetime
else
    listeners(scene::Makie.Scene) = scene.deregister_callbacks
end

if !isdefined(Makie, :set_content_visible!)
    """
        set_content_visible!(content, visible)

    Show or hide a block, or every block placed in a layout. A block hides what is
    inside it by itself.
    """
    function set_content_visible!(layout::GridLayout, visible::Bool)
        foreach(cell -> set_content_visible!(cell.content, visible), layout.content)
        return nothing
    end
    set_content_visible!(block::Makie.Block, visible::Bool) =
        visible ? Makie.unhide!(block) : Makie.hide!(block)
else
    using Makie: set_content_visible!
end

if !isdefined(Makie, :filter_fields!)
    """
        filter_fields!(predicate, form::ParamForm)

    Show the fields whose names satisfy `predicate` and close the rows of the
    others, in one layout update. The widgets keep their values.
    """
    function filter_fields!(predicate, form::Makie.ParamForm)
        layout, changed = form.layout, false
        Makie.with_updates_suspended(layout; update = false) do
            for (field, widget) in form.widgets
                row = first(Makie.GridLayoutBase.gridcontent(widget).span.rows)
                shown = predicate(field)::Bool
                for cell in layout.content
                    cell.span.rows == row:row || continue
                    set_content_visible!(cell.content, shown)
                    !shown && cell.content isa Makie.Textbox && cell.content.focused[] &&
                        (cell.content.focused[] = false)
                end
                index = row - layout.offsets[1]
                size, gap = shown ? Auto() : Makie.Fixed(1), Makie.Fixed(shown ? form.rowgap[] : 0)
                if layout.rowsizes[index] != size
                    rowsize!(layout, row, size)
                    changed = true
                end
                if index < layout.size[1] && layout.addedrowgaps[index] != gap
                    rowgap!(layout, row, gap)
                    changed = true
                end
            end
        end
        changed && Makie.GridLayoutBase.update!(layout)
        return form
    end
end

if hasfield(Makie.Slider, :dragging)
    "Call `f(value)` when the user moves `slider`, not when code sets its value."
    onuservalue(f, slider::Makie.Slider) = on(slider.value) do value
        slider.dragging[] && f(value)
        return nothing
    end
else
    "Call `f(value)` when the user moves `slider`, not when code sets its value."
    onuservalue(f, slider::Makie.Slider) = on(f, slider.user_value)
end

if isdefined(Makie, :over_content)
    """
        packcards!(predicate, stack::GridLayout, cards)

    Show the cards that satisfy `predicate` at the top of `stack`, in their order,
    and hide the others in one collapsed row below them.
    """
    packcards!(predicate, stack::GridLayout, cards) =
        Makie.filter_cards!(predicate, stack, cards; compact = true)
else
    """
        packcards!(predicate, stack::GridLayout, cards)

    Show the cards that satisfy `predicate` at the top of `stack`, in their order,
    and hide the others in one collapsed row below them.
    """
    function packcards!(predicate, stack::GridLayout, cards)
        Makie.with_updates_suspended(stack) do
            shown = Bool[predicate(card)::Bool for card in cards]
            row, hiddenrow = 0, count(shown) + 1
            for (card, show) in zip(cards, shown)
                card.visible[] == show || (card.visible = show)
                show && (row += 1)
                target = stack.offsets[1] + (show ? row : hiddenrow)
                span = Makie.GridLayoutBase.gridcontent(card).span
                span.rows == target:target || (stack[target, span.cols] = card)
                rowsize!(stack, target, show ? Auto() : Makie.Fixed(1))
            end
            Makie.trim!(stack)
        end
        return nothing
    end
end

"""
    startfromblack!(scene, backend) -> nothing

Let `backend` draw `scene` on black, which is what a premultiplied picture needs.
GLMakie does so since Makie 0.25; before, it started from white and a translucent plot
came out too bright. The background itself never shows: see [`coverage`](@ref).
"""
function startfromblack!(scene::Makie.Scene, backend::Module)
    if backend === GLMakie && !isdefined(Makie, :ScrollArea)
        scene.backgroundcolor[] = RGBAf(0, 0, 0, 1)
        scene.clear[] = true
    end
    return nothing
end
