# Which code a farm job runs: an environment, written out as a Project.toml that
# pins every package the job needs to exactly what this machine runs. A worker
# instantiates it, so its frames come from the same code by construction, not by
# comparing hashes after the fact.

"""
    farmenvironment(roots; project = Base.active_project(), portable = true) -> Dict

The Project.toml (as a dictionary) of an environment running what the active
one runs for `roots` (package names): every package they need, by `[deps]`
and weak dependencies as the active manifest resolved them, each pinned.

  - A package developed from a git checkout is a `[sources]` entry with its
    remote's `url`, the checked-out commit as `rev`, and its `subdir` in a
    monorepo. The checkout must be committed and the commit pushed: a worker
    can only fetch what a remote has. Every package that is not is listed in
    one error.
  - A package added from a repository is pinned to its commit the same way;
    one that follows a branch is refused (the branch moves).
  - A registered package gets an exact `[compat]` version, and so does Julia.
    Compat cannot name a build (a JLL's `+2`); JLLs are always pinned by
    `[sources]` to the git tree the manifest records, independently of registry
    freshness, and so is any package with a newer build of the same version.
  - The environment's package preferences come along, as `[preferences]`.

With `portable = false`, developed packages are `path` sources instead, and a
`[content]` table holds the hash of each one's code (`sourcecontent`): an
environment for farm clients on this machine, or for clients that run an
application root of their own (`VIDEOEDITOR_FARM_PROJECT`) holding the same
code in other folders, such as copies synchronized to each machine. It can
render what is not committed yet; [`checkfarmroot`](@ref) compares such a
package by its code, not its path.
"""
function farmenvironment(roots; project::AbstractString = Base.active_project(), portable::Bool = true)
    manifestpath = Base.project_file_manifest_path(project)
    manifestpath === nothing && error("the environment $project has no manifest: instantiate it first")
    entries = Dict(name => only(es) for (name, es) in TOML.parsefile(manifestpath)["deps"])
    for root in roots
        haskey(entries, root) || error("$root is not in the environment $project")
    end
    deps, sources, compat, content = Dict{String, Any}(), Dict{String, Any}(), Dict{String, Any}(), Dict{String, Any}()
    problems = String[]
    for name in sort!(collect(dependencyclosure(entries, roots)))
        entry = entries[name]
        isstdlib(entry) && continue
        deps[name] = entry["uuid"]
        if haskey(entry, "path")
            path = abspath(dirname(manifestpath), entry["path"])
            if portable
                sources[name] = pinnedsource!(problems, name, path)
            else
                sources[name] = Dict{String, Any}("path" => path)
                content[name] = sourcecontent(path)
            end
        elseif haskey(entry, "repo-url")
            rev = get(entry, "repo-rev", "")
            occursin(r"^[0-9a-f]{40}$", rev) ||
                push!(problems, "$name follows \"$rev\" of $(entry["repo-url"]): add it at a commit, or develop it")
            sources[name] = Dict{String, Any}("url" => entry["repo-url"], "rev" => rev)
        else
            version = VersionNumber(entry["version"])
            compat[name] = "=" * string(VersionNumber(version.major, version.minor, version.patch))
            # Registry freshness must not change a job's identity: even the
            # currently newest JLL build is pinned to its code.
            repo = endswith(name, "_jll") ? registeredrepository(entry["uuid"]) : newerbuild(entry["uuid"], version)
            endswith(name, "_jll") && repo === nothing &&
                push!(problems, "$name: no registered repository for its exact build")
            # The tree, not the release tag: some registered builds have no tag.
            repo === nothing || (sources[name] = Dict{String, Any}("url" => repo, "rev" => entry["git-tree-sha1"]))
        end
    end
    isempty(problems) || error("the farm can only render code a worker can fetch:\n  " * join(problems, "\n  "))
    compat["julia"] = "=$(VERSION.major).$(VERSION.minor).$(VERSION.patch)"
    env = Dict{String, Any}("deps" => deps, "sources" => sources, "compat" => compat)
    # Pkg reads `[sources]` and leaves a table of its own alone
    isempty(content) || (env["content"] = content)
    # preferences change what a package does: they travel with its code
    preferences = environmentpreferences(project)
    filter!(p -> haskey(deps, first(p)), preferences)
    isempty(preferences) || (env["preferences"] = preferences)
    return env
end

"""
    registryentries(uuid) -> Vector{Pkg.Registry.PkgInfo}

What each reachable registry that has the package `uuid` says about it.
"""
function registryentries(uuid::AbstractString)
    found = [(registry, get(registry, Base.UUID(uuid), nothing)) for registry in Pkg.Registry.reachable_registries()]
    return [registryinfo(registry, entry) for (registry, entry) in found if entry !== nothing]
end

# Julia 1.13 reads a package's files through its registry; before, an entry held them.
@static if VERSION >= v"1.13-"
    registryinfo(registry, entry) = Pkg.Registry.registry_info(registry, entry)
else
    registryinfo(registry, entry) = Pkg.Registry.registry_info(entry)
end

"The repository of a registered package, without depending on available build versions."
function registeredrepository(uuid::AbstractString)
    entries = registryentries(uuid)
    return isempty(entries) ? nothing : first(entries).repo
end

"""The package preferences an environment sets: its Project.toml's `[preferences]` and its `LocalPreferences.toml`."""
function environmentpreferences(project::AbstractString)
    preferences = Dict{String, Any}(get(TOML.parsefile(project), "preferences", Dict{String, Any}()))
    for name in ("LocalPreferences.toml", "JuliaLocalPreferences.toml")
        file = joinpath(dirname(project), name)
        isfile(file) && mergewith!(merge, preferences, TOML.parsefile(file))
    end
    return preferences
end

"""The packages `roots` need in a manifest's `entries`: themselves, their dependencies and weak dependencies."""
function dependencyclosure(entries, roots)
    seen = Set{String}()
    todo = collect(String, roots)
    while !isempty(todo)
        name = pop!(todo)
        name in seen && continue
        push!(seen, name)
        entry = entries[name]
        for key in ("deps", "weakdeps")
            listed = get(entry, key, String[])
            for dep in (listed isa AbstractDict ? keys(listed) : listed)
                haskey(entries, dep) && push!(todo, dep)
            end
        end
    end
    return seen
end

"""
The repository of the registered package `uuid` if a registry has a newer build
of `version` (same major, minor and patch) than it; `nothing` otherwise.
"""
function newerbuild(uuid::AbstractString, version::VersionNumber)
    isempty(version.build) && return nothing
    same(v) = (v.major, v.minor, v.patch) == (version.major, version.minor, version.patch)
    for info in registryentries(uuid)
        any(v -> same(v) && v > version, keys(info.version_info)) && return info.repo
    end
    return nothing
end

"""A standard library: a manifest entry with no tree hash, path or repository of its own."""
isstdlib(entry) = !any(k -> haskey(entry, k), ("git-tree-sha1", "path", "repo-url"))

"""
The `[sources]` entry of the package checked out at `path`: the remote that has
its commit, the commit, and its folder in the repository. What keeps it from
being fetched exactly goes into `problems`.
"""
function pinnedsource!(problems, name, path)
    top = git(path, "rev-parse", "--show-toplevel")
    if top === nothing
        push!(problems, "$name at $path is not a git checkout")
        return Dict{String, Any}()
    end
    changes = git(path, "status", "--porcelain", "--", ".")
    isempty(changes) || push!(problems, "$name has uncommitted changes in $path")
    head = git(path, "rev-parse", "HEAD")
    # the remote branches holding the commit, `origin/main` or `fork/feature`
    holders = [strip(l) for l in split(something(git(path, "branch", "-r", "--contains", "HEAD"), ""), '\n')
               if !isempty(strip(l)) && !occursin("->", l)]
    if isempty(holders)
        push!(problems, "$name: commit $(head[1:min(end, 10)]) in $path is on no remote branch: push it")
        return Dict{String, Any}()
    end
    remote = first(split(first(holders), '/'))
    source = Dict{String, Any}("url" => git(path, "remote", "get-url", remote), "rev" => head)
    # `top` comes from git, which resolves symlinks: on macOS a temp dir under
    # `/var` is `/private/var` to git, and the unresolved path climbed to `/`.
    subdir = relpath(realpath(path), top)
    subdir == "." || (source["subdir"] = replace(subdir, '\\' => '/'))
    return source
end

"""
    sourcecontent(path) -> String

The hash of a developed package's code at `path`: its `Project.toml`,
`Artifacts.toml` and every file under `src`, `ext` and `assets`, by relative
path. A checkout and a synchronized copy of the same code hash the same; what
else lies in the folder (tests, docs, generated output, `.git`) does not count.
"""
function sourcecontent(path::AbstractString)
    files = [f for f in ("Project.toml", "Artifacts.toml") if isfile(joinpath(path, f))]
    for dir in ("src", "ext", "assets")
        isdir(joinpath(path, dir)) || continue
        for (root, _, names) in walkdir(joinpath(path, dir)), name in names
            startswith(name, '.') || push!(files, replace(relpath(joinpath(root, name), path), '\\' => '/'))
        end
    end
    ctx = SHA.SHA256_CTX()
    for file in sort!(files)
        SHA.update!(ctx, codeunits(file))
        SHA.update!(ctx, read(joinpath(path, file)))
    end
    return bytes2hex(SHA.digest!(ctx))
end

"""Git's answer in `dir`, or `nothing` where git fails (not a checkout)."""
function git(dir, args...)
    out = IOBuffer()
    ok = success(pipeline(Cmd(`git -C $dir $args`); stdout = out, stderr = devnull))
    return ok ? strip(String(take!(out))) : nothing
end

"""
    farmpackages(seq) -> Vector{String}

The packages a farm worker needs to render `seq`: VideoEditor, the backends its
scenes are finished with, and what it loads before it renders (`loadpackages`).
"""
farmpackages(seq::Sequence) = unique(["VideoEditor"; farmbackends(seq); loadpackages(seq)])

"""
    loadpackages(seq) -> Vector{String}

What a farm worker loads before it renders `seq`, beyond VideoEditor and the
backends: the packages its scene recipes come from, and the packages that
implement its effects (see `effectpackages`).
"""
loadpackages(seq::Sequence) = unique([recipepackages(seq);
    String[name for c in seq.clips for fx in c.effects for p in fx.params if p.input!==nothing
        for ref in p.input.inputs for name in inputpackages(ref)];
    String[p for c in seq.clips for fx in c.effects if renderable(fx) for p in effectpackages(op(fx, c.src_in))]])

"""
    effectpackages(op) -> Vector{String}

The packages an effect needs loaded to render, where VideoEditor does not
implement it itself: the OIDN denoiser is OIDNRunner's extension of the editor,
so a worker without OIDNRunner cannot denoise.
"""
effectpackages(::Any) = String[]

"""The packages `seq`'s scene recipes come from (see `packagescene`)."""
recipepackages(seq::Sequence) =
    unique([String(c.source.build["package"]) for c in seq.clips
            if c.source isa SceneSource && c.source.build isa AbstractDict && haskey(c.source.build, "package")])

"""The backends `seq`'s scenes are finished with: what a worker loads and registers."""
farmbackends(seq::Sequence) =
    unique([String(s.bakewith === :auto ? s.backend : s.bakewith)
            for s in unique(c.source for c in seq.clips if c.source isa SceneSource)])
