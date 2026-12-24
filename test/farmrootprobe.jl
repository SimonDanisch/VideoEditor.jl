module FarmRootProbeTests
using Test
include(joinpath(@__DIR__,"..","FarmClient","src","FarmClient.jl"))

@testset "root-mode Julia version probes retain the application project" begin
    project=dirname(Base.active_project())
    julia=`$(joinpath(Sys.BINDIR,Base.julia_exename()))`
    command=FarmClient.versioncommand(julia,project)
    @test "--project=$project" in command.exec
    @test "--startup-file=no" in command.exec
    @test read(command,String)==string(VERSION)
    # Inspect the general-purpose client mode without executing in another env.
    portable=FarmClient.versioncommand(julia,"")
    @test !any(startswith("--project"),portable.exec)
end

if Sys.isunix()
    @testset "renderer shutdown waits for stubborn processes to exit" begin
        renderer = open(`sh -c 'trap "" TERM; printf "ready\n"; while :; do read line; done'`, "r+")
        @test readline(renderer) == "ready"
        FarmClient.stop!(renderer; grace = 0.1, terminate = 0.1)
        @test !process_running(renderer)
        @test renderer.termsignal == Base.SIGKILL
    end

    @testset "a GPU takes one job at a time, and nothing on disk holds it" begin
        mktempdir() do root
            client = FarmClient.Client("all", "127.0.0.1:1"; root)
            # A renderer that closes its output while starting, once the file `go` is there.
            go = joinpath(root, "go")
            renderer = `sh -c 'while [ ! -e "$0" ]; do sleep 0.05; done; exec >&-; while read line; do :; done' $go`
            render(index) = FarmClient.slotsession(client, 1, "job", (index = index, name = "GPU $index"), renderer,
                                                   root, root, String[], String[])
            stopped = r"stopped while starting"
            first = @async render(1)
            @test timedwait(() -> isfile(joinpath(root, "logs", "job-gpu1.log")), 30) === :ok
            @test_throws "GPU 1 is busy with another job" render(1)
            touch(go)
            @test_throws stopped render(2)                       # another GPU is free
            @test_throws stopped (try wait(first) catch e; throw(e.task.exception) end)
            @test_throws stopped render(1)                       # and so is the first one again
            @test sort(readdir(root)) == ["envs", "go", "jobs", "logs"]
        end
    end
end
end
