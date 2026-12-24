# A farm job's code is an environment pinned to what this machine runs (see
# `farmenvironment`), and its messages are TOML headers with byte payloads. Both
# are checked here without a GPU: the environment against a throwaway git
# repository with a local remote, the messages over a real TCP connection.

using Test, Sockets
import VideoEditor as VE

"Run git in `dir` with a fixed identity, as the test's commits need one."
gitin(dir, args...) = run(pipeline(`git -C $dir -c user.email=farm@test -c user.name=farm $args`;
                                    stdout = devnull, stderr = devnull))

@testset "a job's environment pins what this machine runs" begin
    mktempdir() do dir
        remote = joinpath(dir, "remote.git")
        run(pipeline(`git init --bare -q $remote`; stdout = devnull))
        checkout = joinpath(dir, "monorepo")
        mkpath(checkout)
        gitin(checkout, "init", "-q", "-b", "main")
        gitin(checkout, "remote", "add", "origin", remote)
        # a package in a subfolder of a monorepo
        pkg = joinpath(checkout, "Probe")
        mkpath(joinpath(pkg, "src"))
        uuid = "0b9a3c1e-4d5f-4a6b-9c7d-8e9f0a1b2c3d"
        write(joinpath(pkg, "Project.toml"), "name = \"Probe\"\nuuid = \"$uuid\"\nversion = \"0.1.0\"\n")
        write(joinpath(pkg, "src", "Probe.jl"), "module Probe end\n")
        gitin(checkout, "add", ".")
        gitin(checkout, "commit", "-q", "-m", "probe")
        gitin(checkout, "push", "-q", "origin", "main")
        head = readchomp(`git -C $checkout rev-parse HEAD`)
        # an environment developing it, with a registered package and a stdlib
        env = joinpath(dir, "env")
        mkpath(env)
        write(joinpath(env, "Project.toml"), """
        [deps]
        Probe = "$uuid"
        [preferences.Probe]
        quality = "high"
        """)
        write(joinpath(env, "Manifest.toml"), """
        julia_version = "$VERSION"
        manifest_format = "2.0"
        [[deps.Probe]]
        deps = ["Rexported", "Dates", "libpng_jll", "pocl_standalone_jll"]
        path = "../monorepo/Probe"
        uuid = "$uuid"
        version = "0.1.0"
        [[deps.Rexported]]
        git-tree-sha1 = "0000000000000000000000000000000000000000"
        uuid = "1c2d3e4f-5a6b-4c7d-8e9f-0a1b2c3d4e5f"
        version = "2.3.4+1"
        [[deps.Dates]]
        uuid = "ade2ca70-3891-5945-98fb-dc099432e06a"
        version = "1.11.0"
        [[deps.libpng_jll]]
        git-tree-sha1 = "32781be40fe86735af02eae0dd22754e4b5f779d"
        uuid = "b53b4c65-9356-5827-b1ea-8c7a1a84506f"
        version = "1.6.59+0"
        [[deps.pocl_standalone_jll]]
        git-tree-sha1 = "08415d7a450af8e59727af27bec9e9e61aa75944"
        uuid = "54f56a70-6062-5590-a942-1226658f6c83"
        version = "7.2.2+11"
        """)
        project = joinpath(env, "Project.toml")
        pinned = VE.farmenvironment(["Probe"]; project)
        @test pinned["sources"]["Probe"] == Dict("url" => remote, "rev" => head, "subdir" => "Probe")
        @test pinned["compat"]["Rexported"] == "=2.3.4"          # a build number cannot be a compat entry
        # …so a JLL whose build is not its version's newest (1.6.59+1 is registered)
        # is pinned to its git tree
        @test pinned["compat"]["libpng_jll"] == "=1.6.59"
        @test pinned["sources"]["libpng_jll"] ==
              Dict("url" => "https://github.com/JuliaBinaryWrappers/libpng_jll.jl.git", "rev" => "32781be40fe86735af02eae0dd22754e4b5f779d")
        # Always pin the build, including when this registry has no newer one.
        @test pinned["sources"]["pocl_standalone_jll"] ==
              Dict("url" => "https://github.com/JuliaBinaryWrappers/pocl_standalone_jll.jl.git", "rev" => "08415d7a450af8e59727af27bec9e9e61aa75944")
        @test pinned["compat"]["julia"] == "=$(VERSION.major).$(VERSION.minor).$(VERSION.patch)"
        @test !haskey(pinned["deps"], "Dates")                   # standard libraries come with Julia
        @test pinned["preferences"]["Probe"]["quality"] == "high"
        # a package added from a monorepo's branch is its tree: what this machine
        # runs, also once the branch has moved on
        tree = readchomp(`git -C $checkout rev-parse HEAD:Probe`)
        following = joinpath(dir, "following")
        mkpath(following)
        write(joinpath(following, "Project.toml"), "[deps]\nProbe = \"$uuid\"\n")
        write(joinpath(following, "Manifest.toml"), """
        julia_version = "$VERSION"
        manifest_format = "2.0"
        [[deps.Probe]]
        git-tree-sha1 = "$tree"
        repo-rev = "main"
        repo-subdir = "Probe"
        repo-url = "$remote"
        uuid = "$uuid"
        version = "0.1.0"
        """)
        for portable in (true, false)
            added = VE.farmenvironment(["Probe"]; project = joinpath(following, "Project.toml"), portable)
            @test added["sources"]["Probe"] == Dict("url" => remote, "rev" => tree)
        end
        @test split(readchomp(`git -C $remote ls-tree --name-only $tree`)) == ["Project.toml", "src"]
        # a path source comes with its code's hash: a copy elsewhere is the same
        # code, whatever else lies beside it, and an edit is not
        local_env = VE.farmenvironment(["Probe"]; project, portable = false)
        @test local_env["sources"]["Probe"] == Dict("path" => pkg)
        @test local_env["content"]["Probe"] == VE.sourcecontent(pkg)
        elsewhere = mktempdir()
        cp(joinpath(pkg, "src"), joinpath(elsewhere, "src"))
        cp(joinpath(pkg, "Project.toml"), joinpath(elsewhere, "Project.toml"))
        write(joinpath(elsewhere, "notes.md"), "not code\n")
        @test VE.sourcecontent(elsewhere) == local_env["content"]["Probe"]
        write(joinpath(elsewhere, "src", "more.jl"), "# more code\n")
        @test VE.sourcecontent(elsewhere) != local_env["content"]["Probe"]
        # what a worker could not fetch is refused, by name
        write(joinpath(pkg, "src", "draft.jl"), "# not committed\n")
        @test_throws r"Probe has uncommitted changes" VE.farmenvironment(["Probe"]; project)
        gitin(checkout, "add", ".")
        gitin(checkout, "commit", "-q", "-m", "draft")
        @test_throws r"is on no remote branch: push it" VE.farmenvironment(["Probe"]; project)
        gitin(checkout, "push", "-q", "origin", "main")
        @test VE.farmenvironment(["Probe"]; project)["sources"]["Probe"]["rev"] ==
              readchomp(`git -C $checkout rev-parse HEAD`)
    end
end

@testset "farm messages over TCP" begin
    server = listen(ip"127.0.0.1", 0)
    port = getsockname(server)[2]
    # `peer`, not `sock`: inside a testset the task would share the client's variable
    echo = errormonitor(@async begin
        peer = accept(server)
        while !eof(peer)
            header, payload = VE.receivemessage(peer)
            VE.sendmessage(peer, merge(header, Dict("echoed" => true)), reverse(payload))
        end
        close(peer)
    end)
    sock = Sockets.connect(ip"127.0.0.1", port)
    big = rand(UInt8, 3_000_000)                          # a frame's PNG is megabytes
    VE.sendmessage(sock, Dict{String, Any}("command" => "frames", "frames" => [3, 1]), big)
    header, payload = VE.receivemessage(sock)
    @test header["frames"] == [3, 1] && header["echoed"]
    @test payload == reverse(big)
    VE.sendmessage(sock, Dict{String, Any}("error" => "frame 3: no such clip"))
    header, payload = VE.receivemessage(sock)
    @test VE.farmerror(header) == "frame 3: no such clip" && isempty(payload)
    close(sock)
    wait(echo)
    close(server)
end

@testset "a frame and its planes are one farm message" begin
    traced = VE.FarmLayer(1, typemax(UInt64) - 7, 12, rand(UInt8, 300), rand(UInt8, 5_000))
    label = VE.FarmLayer(2, UInt64(5), 12, rand(UInt8, 200), UInt8[])
    result = (frame = 40, png = rand(UInt8, 1_000), seconds = 1.5, layers = [traced, label])
    header, payload = VE.farmmessage(result)
    # what a farm client relays: TOML and bytes, an id past Int64 included
    header = VE.TOML.parse(sprint(VE.TOML.print, header))
    back = VE.farmresult(header, payload)
    @test (back.frame, back.png, back.seconds) == (result.frame, result.png, result.seconds)
    @test [(l.track, l.id, l.frame, l.png, l.hdr) for l in back.layers] ==
          [(l.track, l.id, l.frame, l.png, l.hdr) for l in result.layers]
    @test_throws ErrorException VE.farmresult(header, vcat(payload, UInt8[1]))
end

# FarmClient is a package of its own, standard library only: loaded here from source.
isdefined(Main, :FarmClient) || include(joinpath(pkgdir(VE), "FarmClient", "src", "FarmClient.jl"))

@testset "farm client: addresses and GPU selectors" begin
    @test FarmClient.splitaddress("192.168.1.20:8080") == ("192.168.1.20", 8080)
    @test FarmClient.splitaddress("render.local") == ("render.local", VE.FARM_PORT)
    @test FarmClient.splitaddress("[fe80::1]:7601") == ("fe80::1", 7601)
    @test_throws ArgumentError FarmClient.splitaddress("a:b:c")
    gpus = [Dict{String, Any}("index" => 1, "name" => "AMD Radeon RX 7900 XTX (RADV NAVI31)"),
            Dict{String, Any}("index" => 2, "name" => "NVIDIA RTX 4000 Ada Generation"),
            Dict{String, Any}("index" => 3, "name" => "llvmpipe (LLVM 23.1.1, 256 bits)")]
    pick(s) = [g["index"] for g in FarmClient.selected(s, gpus)]
    @test pick("7900") == pick("radeon") == [1]
    @test pick("nvidia") == pick("2") == [2]
    @test pick("3") == [3]                       # an index, not the 3 in NAVI31 or LLVM 23
    @test pick("4000") == [2] && isempty(pick("matrox"))
end
