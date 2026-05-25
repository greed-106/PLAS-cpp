set_project("PlasCpp")
set_version("0.1.0")

add_rules("mode.debug", "mode.release")
set_languages("c++20")
set_warnings("all")

option("tools")
    set_default(false)
    set_showmenu(true)
    set_description("Build PLAS command line tools")
option_end()

option("tests")
    set_default(false)
    set_showmenu(true)
    set_description("Build PLAS C++ tests")
option_end()

includes("src/core")
includes("src/tools")
includes("tests")
