target("plas_cuda")
    set_kind("static")
    set_languages("c++20")
    add_values("cuda.build.devlink", true)
    add_files("PlasSorter.cu")
    add_files("PlasTypes.cpp", "PlasUtilities.cpp")
    add_includedirs("../../include", {public = true})
    if get_config("cuda") then
        add_includedirs(path.join(get_config("cuda"), "include"), {public = true})
    end
    add_cuflags("--expt-relaxed-constexpr", "--extended-lambda")
    add_cugencodes("sm_75", "sm_80", "sm_86", "sm_89", "sm_90")
    add_syslinks("cudart", {public = true})
