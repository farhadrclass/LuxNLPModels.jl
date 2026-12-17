# LuxNLPModels.jl

`LuxNLPModels.jl` provides an interface between neural networks defined with
[Lux.jl](https://lux.csail.mit.edu) and the
[NLPModels.jl](https://github.com/JuliaSmoothOptimizers/NLPModels.jl) API, enabling solvers from
[JuliaSmoothOptimizers](https://jso.dev) (such as
[JSOSolvers.jl](https://github.com/JuliaSmoothOptimizers/JSOSolvers.jl)) to train them.

## Installation

```julia
using Pkg
Pkg.add("LuxNLPModels")
```

## Quick start

```julia
using LuxNLPModels, Lux, JSOSolvers, MLUtils

model = Chain(Dense(2 => 16, tanh), Dense(16 => 1))
x = randn(Float32, 2, 1000)
y = sin.(x[1:1, :])

nlp = LuxNLPModel(model, DataLoader((x, y); batchsize = 100, shuffle = true); hess_available = false)
stats = R2(nlp; callback = (nlp, solver, stats) -> (stats.iter > 0 && minibatch_next_train!(nlp)), max_iter = 100)

nls = LuxNLSModel(model, [(x, y)]; jac_residual_available = false)
stats = R2NLS(nls; subsolver = LSMRSubsolver)
```
