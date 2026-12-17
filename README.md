# LuxNLPModels.jl

[![Stable](https://img.shields.io/badge/docs-stable-blue.svg)](https://jso.dev/LuxNLPModels.jl/stable)
[![Dev](https://img.shields.io/badge/docs-dev-blue.svg)](https://jso.dev/LuxNLPModels.jl/dev)
[![Build Status](https://github.com/JuliaSmoothOptimizers/LuxNLPModels.jl/workflows/CI/badge.svg?branch=main)](https://github.com/JuliaSmoothOptimizers/LuxNLPModels.jl/actions?query=workflow%3ACI)

`LuxNLPModels.jl` provides an interface between neural networks defined with
[Lux.jl](https://lux.csail.mit.edu) and the
[NLPModels.jl](https://github.com/JuliaSmoothOptimizers/NLPModels.jl) API, so that solvers such as
those of [JSOSolvers.jl](https://github.com/JuliaSmoothOptimizers/JSOSolvers.jl) can train them.
It serves as the [Lux.jl](https://lux.csail.mit.edu) successor to
[FluxNLPModels.jl](https://github.com/JuliaSmoothOptimizers/FluxNLPModels.jl).
The optimization variables are the flattened parameters of the network.

- `LuxNLPModel` evaluates a loss `loss_f(ŷ, y)` on the current training minibatch:
  `obj`, `grad!`, `objgrad!`, `hprod!`, `hess_structure!`, `hess_coord!`.
- `LuxNLSModel` evaluates residuals `residual_f(ŷ, y)` on the current training minibatch, with
  objective `½‖F‖²`: `residual!`, `jprod_residual!`, `jtprod_residual!`, `jac_structure_residual!`,
  `jac_coord_residual!`, as well as single-pass `obj`, `grad!`, and `objgrad!`.

The explicit Hessian and Jacobian are dense; pass `hess_available = false` (or
`jac_residual_available = false`) and prefer matrix-free products for anything beyond small CPU
networks.

## Minibatches

The training and test data are iterators over minibatches, e.g. `MLUtils.DataLoader`s, and
`minibatch_next_train!(nlp)` selects the next training minibatch (returning `false` at the end of an
epoch after resetting to the first minibatch).
Use `[(x, y)]` for the full batch. For `LuxNLSModel`, all minibatches must yield the same number of
residuals (pass `partial = false` to `MLUtils.DataLoader`).

```julia
using LuxNLPModels, Lux, JSOSolvers, MLUtils

model = Chain(Dense(2 => 16, tanh), Dense(16 => 1))
x = randn(Float32, 2, 1000)
y = sin.(x[1:1, :])

loader = DataLoader((x, y); batchsize = 100, shuffle = true)
nlp = LuxNLPModel(model, loader; hess_available = false)
callback = (nlp, solver, stats) -> begin
  if stats.iter > 0 && stats.step_status == :accepted
    minibatch_next_train!(nlp)
    grad!(nlp, solver.x, solver.gx)
  end
end
stats = R2(nlp; callback = callback, max_iter = 100)

nls = LuxNLSModel(model, [(x, y)]; jac_residual_available = false)
stats = R2NLS(nls; subsolver = LSMRSubsolver)
```

A callback that changes the minibatch changes the objective under the solver, which still holds
values from the previous minibatch:
- `example/ode_residual.jl` shows how to refresh the residual, gradient, objective, and dual norm
  inside an `R2NLS` callback.
- `R2` stores the current objective value in a local variable, so its step acceptance ratio ρ still
  compares consecutive minibatches; advancing only on `stats.step_status == :accepted` and
  refreshing `solver.gx` avoids stepping along stale gradients after rejected steps.

Pass `device = gpu_device()` to the constructor to work on the GPU.
Evaluations do not mutate `nlp.st`; for networks with stateful layers (`BatchNorm`, `Dropout`), call
`update_state!(nlp, w)` at accepted steps to update running statistics or RNG state.

## Custom batch types

The objective and the residual are computed by `local_loss(nlp, ps, batch)` and
`local_residual(nlp, ps, batch)`, where `ps` is a `ComponentArray` of network parameters.
To use data that are not `(x, y)` tuples, add a method for your batch type and mark the struct with
`Adapt.@adapt_structure` for GPU support; see `example/ode_residual.jl`.

## Examples

- `example/MNIST_mlp.jl`: a multilayer perceptron on MNIST, trained with `R2` and with `Adam`.
- `example/ode_residual.jl`: a network fitted to the solution of an ODE through its residuals, with
  `R2NLS` on the full batch, and with `R2NLS` and `Adam` on minibatches.

## Bug reports and discussions

If you think you found a bug, feel free to open an
[issue](https://github.com/JuliaSmoothOptimizers/LuxNLPModels.jl/issues).
Focused suggestions and requests can also be opened as issues. Before opening a pull request, start
an issue or a discussion on the topic, please.

If you want to ask a question not suited for a bug report, feel free to start a discussion
[here](https://github.com/JuliaSmoothOptimizers/Organization/discussions). This forum is for general
discussion about this repository and the
[JuliaSmoothOptimizers](https://github.com/JuliaSmoothOptimizers) organization, so questions about
any of our packages are welcome.
