if has_config("tools") then
    target("plas_benchmark")
        set_kind("binary")
        set_languages("c++20")
        add_files("PlasBenchmark.cpp")
        add_deps("plas_cuda")

    target("plas_trace_compare")
        set_kind("binary")
        set_languages("c++20")
        add_files("PlasTraceCompare.cpp")
        add_deps("plas_cuda")

    target("plas_sort_ply")
        set_kind("binary")
        set_languages("c++20")
        add_files("PlasSortPly.cpp")
        add_deps("plas_cuda")

    target("plas_replay_runner")
        set_kind("binary")
        set_languages("c++20")
        add_files("PlasReplayRunner.cpp")
        add_deps("plas_cuda")
end
