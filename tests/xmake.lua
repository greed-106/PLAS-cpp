if has_config("tests") then
    target("plas_core_tests")
        set_kind("binary")
        set_languages("c++20")
        add_files("PlasCoreTests.cpp")
        add_deps("plas_cuda")
end
