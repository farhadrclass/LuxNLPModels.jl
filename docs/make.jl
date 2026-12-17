using Documenter
using LuxNLPModels

DocMeta.setdocmeta!(LuxNLPModels, :DocTestSetup, :(using LuxNLPModels); recursive = true)

makedocs(;
  modules = [LuxNLPModels],
  doctest = true,
  linkcheck = false,
  authors = "JuliaSmoothOptimizers Contributors",
  repo = "https://github.com/JuliaSmoothOptimizers/LuxNLPModels.jl/blob/{commit}{path}#{line}",
  sitename = "LuxNLPModels.jl",
  format = Documenter.HTML(;
    prettyurls = get(ENV, "CI", nothing) == "true",
    canonical = "https://jso.dev/LuxNLPModels.jl",
    assets = ["assets/style.css"],
  ),
  pages = ["Home" => "index.md", "Reference" => "reference.md"],
)

deploydocs(;
  repo = "github.com/JuliaSmoothOptimizers/LuxNLPModels.jl.git",
  push_preview = true,
  devbranch = "main",
)
