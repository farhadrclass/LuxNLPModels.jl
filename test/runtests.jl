using LinearAlgebra, Random, Test
using Adapt, Aqua, JLArrays, JSOSolvers, Lux, NLPModels, NLPModelsTest
using LuxNLPModels

@testset "Aqua" begin
  Aqua.test_all(LuxNLPModels)
end

model = Chain(Dense(2 => 8, tanh), Dense(8 => 1))
X = randn(Xoshiro(0), 2, 120)
Y = sin.(X[1:1, :]) .+ X[2:2, :] .^ 2
ps = f64(Lux.initialparameters(Xoshiro(1), model))
batches(b) = [(X[:, i:(i + b - 1)], Y[:, i:(i + b - 1)]) for i = 1:b:size(X, 2)]

function fd_check(f, ∇f, w; h = 1e-6)
  v = randn(Xoshiro(2), length(w))
  fd = (f(w + h * v) - f(w - h * v)) / (2h)
  return norm(fd - ∇f(w) * v) / norm(fd)
end

@testset "LuxNLPModel" begin
  nlp = LuxNLPModel(model, [(X, Y)]; ps = ps)
  w = nlp.meta.x0
  @test unconstrained(nlp)
  @test nlp.meta.name == "LuxNLPModel"
  @test nlp.meta.hess_available && nlp.meta.hprod_available
  @test !LuxNLPModel(model, [(X, Y)]; ps = ps, hess_available = false).meta.hess_available
  @test LuxNLPModel(model, [(X, Y)]; ps = ps, hess_available = false).meta.nnzh == 0
  @test LuxNLSModel(model, [(X, Y)]; ps = ps, name = "test").meta.name == "test"
  @test nlp.meta.nvar == Lux.parameterlength(model)
  @test obj(nlp, w) ≈ MSELoss()(first(model(X, ps, Lux.initialstates(Xoshiro(1), model))), Y)
  f, g = objgrad(nlp, w)
  @test f ≈ obj(nlp, w)
  @test g ≈ grad(nlp, w)
  @test fd_check(w -> obj(nlp, w), w -> grad(nlp, w)', w) < 1e-7
  @test fd_check(w -> grad(nlp, w), w -> Matrix(hess(nlp, w)), w) < 1e-7
  v = randn(Xoshiro(3), nlp.meta.nvar)
  @test hprod(nlp, w, v) ≈ Matrix(hess(nlp, w)) * v
  @test hprod(nlp, w, Float64[], v) ≈ hprod(nlp, w, v)
  @test hprod(nlp, w, v; obj_weight = 2.0) ≈ 2 * hprod(nlp, w, v)
  @test iszero(hprod(nlp, w, v; obj_weight = 0.0))
  @test iszero(hess(nlp, w; obj_weight = 0.0))
  @test neval_obj(nlp) > 0 && neval_grad(nlp) > 0 && neval_hprod(nlp) > 0 && neval_hess(nlp) > 0

  # Mixed precision (Float32 parameters with Float64 data) returns Float32 objective
  nlp32 = LuxNLPModel(model, [(X, Y)]; rng = Xoshiro(1))
  @test obj(nlp32, nlp32.meta.x0) isa Float32
  @test first(objgrad(nlp32, nlp32.meta.x0)) isa Float32
  @test R2(nlp32; max_iter = 5).objective isa Float32

  # NLPModelsTest view_subarray & check helpers
  view_subarray_nlp(nlp)
end

@testset "LuxNLSModel" begin
  nls = LuxNLSModel(model, [(X, Y)]; ps = ps)
  w = nls.meta.x0
  @test nls.nls_meta.nequ == 120
  @test nls.nls_meta.jac_residual_available
  @test !nls.nls_meta.hess_residual_available && !nls.nls_meta.hprod_residual_available
  @test !nls.meta.hess_available && !nls.meta.hprod_available
  nls_nojac = LuxNLSModel(model, [(X, Y)]; ps = ps, jac_residual_available = false)
  @test !nls_nojac.nls_meta.jac_residual_available && nls_nojac.nls_meta.nnzj == 0
  @test obj(nls, w) ≈ norm(residual(nls, w))^2 / 2
  f, g = objgrad(nls, w)
  @test f ≈ obj(nls, w)
  @test g ≈ grad(nls, w)
  @test fd_check(w -> residual(nls, w), w -> Matrix(jac_residual(nls, w)), w) < 1e-7
  v = randn(Xoshiro(3), nls.meta.nvar)
  u = randn(Xoshiro(4), nls.nls_meta.nequ)
  @test jprod_residual(nls, w, v) ≈ Matrix(jac_residual(nls, w)) * v
  @test dot(u, jprod_residual(nls, w, v)) ≈ dot(jtprod_residual(nls, w, u), v)
  @test iszero(jtprod_residual(nls, w, zeros(nls.nls_meta.nequ)))
  @test grad(nls, w) ≈ jtprod_residual(nls, w, residual(nls, w))
  view_subarray_nls(nls; exclude = [jth_hess_residual, hprod_residual])
  view_subarray_nlp(nls; exclude = [hess, hess_coord, hprod])

  # Partial batch residual length mismatch throws clear DimensionMismatch
  bad_batches = [(X[:, 1:40], Y[:, 1:40]), (X[:, 41:60], Y[:, 41:60])]
  nls_partial = LuxNLSModel(model, bad_batches; ps = ps)
  minibatch_next_train!(nls_partial)
  @test_throws DimensionMismatch residual(nls_partial, w)
end

struct Points{A}
  x::A
end
Adapt.@adapt_structure Points

function LuxNLPModels.local_residual(nlp::AbstractLuxNLSModel, ps, b::Points)
  ŷ, _ = nlp.model(b.x, ps, nlp.st)
  return vec(ŷ .- sin.(b.x[1:1, :]))
end

struct ZeroBatch end
LuxNLPModels.local_loss(::AbstractLuxNLPModel, ps, ::ZeroBatch) = zero(eltype(ps))

@testset "custom batch type & zero gradient" begin
  nls = LuxNLSModel(model, [Points(X)]; ps = ps)
  w = nls.meta.x0
  @test nls.nls_meta.nequ == 120
  @test residual(nls, w) ≈ vec(first(model(X, ps, nls.st)) .- sin.(X[1:1, :]))
  v = randn(Xoshiro(3), nls.meta.nvar)
  u = randn(Xoshiro(4), nls.nls_meta.nequ)
  @test dot(u, jprod_residual(nls, w, v)) ≈ dot(jtprod_residual(nls, w, u), v)

  nlp_zero = LuxNLPModel(model, [ZeroBatch()]; ps = ps)
  @test iszero(grad(nlp_zero, w))
  f0, g0 = objgrad(nlp_zero, w)
  @test iszero(f0) && iszero(g0)
end

@testset "minibatches & update_state!" begin
  train, test = batches(40), batches(60)
  nlp = LuxNLPModel(model, train, test; ps = ps)
  @test nlp.current_training_minibatch == train[1]
  @test nlp.current_test_minibatch == test[1]
  @test minibatch_next_train!(nlp)
  @test nlp.current_training_minibatch == train[2]
  @test minibatch_next_train!(nlp)
  @test !minibatch_next_train!(nlp)
  @test nlp.current_training_minibatch == train[1]
  @test minibatch_next_train!(nlp)
  reset_minibatch_train!(nlp)
  @test nlp.current_training_minibatch == train[1]
  @test minibatch_next_test!(nlp)
  @test !minibatch_next_test!(nlp)
  @test nlp.current_test_minibatch == test[1]
  reset_minibatch_test!(nlp)
  @test nlp.current_test_minibatch == test[1]
  nls = LuxNLSModel(model, train; ps = ps)
  @test nls.nls_meta.nequ == 40
  minibatch_next_train!(nls)
  @test residual(nls, nls.meta.x0) ≈ vec(first(model(train[2][1], ps, nls.st)) .- train[2][2])

  bn_model = Chain(Dense(2 => 4), BatchNorm(4, relu), Dense(4 => 1))
  ps_bn = f64(Lux.initialparameters(Xoshiro(1), bn_model))
  st_bn = f64(Lux.initialstates(Xoshiro(1), bn_model))
  nlp_bn = LuxNLPModel(bn_model, train; ps = ps_bn, st = st_bn)
  @test iszero(nlp_bn.st.layer_2.running_mean)
  update_state!(nlp_bn, nlp_bn.meta.x0)
  @test !iszero(nlp_bn.st.layer_2.running_mean)
end

@testset "accuracy" begin
  classifier = Chain(Dense(2 => 3))
  labels = Float64.((1:3) .== permutedims(rand(Xoshiro(5), 1:3, 120)))
  ps3 = f64(Lux.initialparameters(Xoshiro(1), classifier))
  nlp = LuxNLPModel(
    classifier,
    [(X, labels)];
    ps = ps3,
    loss_f = CrossEntropyLoss(; logits = Val(true)),
  )
  acc = accuracy(nlp, nlp.meta.x0)
  @test 0 ≤ acc ≤ 1
  @test accuracy(nlp, nlp.meta.x0; data_loader = [(X, labels)]) == acc

  nlp_reg = LuxNLPModel(model, [(X, Y)]; ps = ps)
  @test_throws ArgumentError accuracy(nlp_reg, nlp_reg.meta.x0)
end

@testset "solvers" begin
  for solver in (R2, lbfgs, trunk, R2N)
    nlp = LuxNLPModel(model, [(X, Y)]; ps = ps)
    stats = solver(nlp; max_iter = 50)
    @test stats.objective < obj(nlp, nlp.meta.x0) / 2
  end
  for subsolver in (LSMRSubsolver, QRMumpsSubsolver)
    nls = LuxNLSModel(model, [(X, Y)]; ps = ps)
    stats = R2NLS(nls; subsolver = subsolver, max_iter = 50)
    @test stats.objective < obj(nls, nls.meta.x0) / 2
  end
  nls = LuxNLSModel(model, [(X, Y)]; ps = ps)
  @test trunk(nls; max_iter = 50).objective < obj(nls, nls.meta.x0) / 2
  nlp = LuxNLPModel(model, batches(40); ps = ps)
  callback = (nlp, solver, stats) -> (stats.iter > 0 && minibatch_next_train!(nlp))
  stats = R2(nlp; max_iter = 30, callback = callback)
  @test stats.status == :max_iter
end

@testset "GPU arrays (JLArray)" begin
  JLArrays.allowscalar(false)
  device = x -> adapt(JLArray, x)
  nlp = LuxNLPModel(model, batches(40); ps = ps, device = device, hess_available = false)
  nlp_cpu = LuxNLPModel(model, batches(40); ps = ps, hess_available = false)
  w, v = nlp.meta.x0, copy(nlp.meta.x0)
  @test w isa JLArray
  @test obj(nlp, w) ≈ obj(nlp_cpu, Array(w))
  @test Array(grad(nlp, w)) ≈ grad(nlp_cpu, Array(w))
  @test Array(hprod(nlp, w, v)) ≈ hprod(nlp_cpu, Array(w), Array(v))
  @test minibatch_next_train!(nlp) && nlp.current_training_minibatch[1] isa JLArray

  nls = LuxNLSModel(model, batches(40); ps = ps, device = device, jac_residual_available = false)
  nls_cpu = LuxNLSModel(model, batches(40); ps = ps, jac_residual_available = false)
  u = adapt(JLArray, ones(40))
  @test Array(residual(nls, w)) ≈ residual(nls_cpu, Array(w))
  @test obj(nls, w) ≈ obj(nls_cpu, Array(w))
  @test Array(grad(nls, w)) ≈ grad(nls_cpu, Array(w))
  @test Array(jprod_residual(nls, w, v)) ≈ jprod_residual(nls_cpu, Array(w), Array(v))
  @test Array(jtprod_residual(nls, w, u)) ≈ jtprod_residual(nls_cpu, Array(w), ones(40))
  @test trunk(nls; max_iter = 5).solution isa JLArray

  # Custom batch struct with Adapt.@adapt_structure on JLArray
  nls_pts =
    LuxNLSModel(model, [Points(X)]; ps = ps, device = device, jac_residual_available = false)
  @test nls_pts.current_training_minibatch.x isa JLArray
  @test Array(residual(nls_pts, w)) ≈ residual(LuxNLSModel(model, [Points(X)]; ps = ps), Array(w))

  # Accuracy on JLArray
  classifier = Chain(Dense(2 => 3))
  labels = Float64.((1:3) .== permutedims(rand(Xoshiro(5), 1:3, 120)))
  ps3 = f64(Lux.initialparameters(Xoshiro(1), classifier))
  nlp_acc_gpu = LuxNLPModel(classifier, [(X, labels)]; ps = ps3, device = device)
  nlp_acc_cpu = LuxNLPModel(classifier, [(X, labels)]; ps = ps3)
  @test accuracy(nlp_acc_gpu, nlp_acc_gpu.meta.x0) ≈ accuracy(nlp_acc_cpu, nlp_acc_cpu.meta.x0)
end
