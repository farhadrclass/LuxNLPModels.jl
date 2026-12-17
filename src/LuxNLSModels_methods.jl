"""
    F = local_residual(nlp, ps, batch)

Evaluate the residual vector of `nlp` on `batch` with the network parameters `ps`,
a `ComponentArray`.
The default method computes `vec(nlp.residual_f(ŷ, y))` for a batch `(x, y)`.
Add a method for another batch type to define another residual.
"""
function local_residual(nlp::AbstractLuxNLSModel, ps, (x, y)::Tuple)
  ŷ, _ = nlp.model(x, ps, nlp.st)
  return vec(nlp.residual_f(ŷ, y))
end

residual_w(nlp, w, batch) = local_residual(nlp, ComponentArray(w, nlp.ps_axes), batch)

function _check_residual_length(nlp::AbstractLuxNLSModel, r::AbstractVector)
  length(r) == nlp.nls_meta.nequ || throw(
    DimensionMismatch(
      "current minibatch produced $(length(r)) residuals, expected nls_meta.nequ = $(nlp.nls_meta.nequ) (if using DataLoader, pass partial = false)",
    ),
  )
  return r
end

function _jprod_residual(nlp, w, v, batch)
  T = promote_type(eltype(w), eltype(v))
  return ForwardDiff.derivative(t -> residual_w(nlp, w .+ t .* v, batch), zero(T))
end

_pullback_residual(nlp, w, batch) = Zygote.pullback(w -> residual_w(nlp, w, batch), w)

_jac_dense_residual(nlp, w, batch) = ForwardDiff.jacobian(w -> residual_w(nlp, w, batch), w)

"""
    Fx = residual!(nlp, w, Fx)

Evaluate the residual on the current training minibatch.
"""
function NLPModels.residual!(nlp::AbstractLuxNLSModel, w::AbstractVector, Fx::AbstractVector)
  @lencheck nlp.meta.nvar w
  @lencheck nlp.nls_meta.nequ Fx
  increment!(nlp, :neval_residual)
  r = _check_residual_length(nlp, residual_w(nlp, w, nlp.current_training_minibatch))
  Fx .= r
  return Fx
end

"""
    Jv = jprod_residual!(nlp, w, v, Jv)

Evaluate `J(w) v`, with ForwardDiff.
"""
function NLPModels.jprod_residual!(
  nlp::AbstractLuxNLSModel,
  w::AbstractVector,
  v::AbstractVector,
  Jv::AbstractVector,
)
  @lencheck nlp.meta.nvar w v
  @lencheck nlp.nls_meta.nequ Jv
  increment!(nlp, :neval_jprod_residual)
  r_dot = _check_residual_length(nlp, _jprod_residual(nlp, w, v, nlp.current_training_minibatch))
  Jv .= r_dot
  return Jv
end

"""
    Jtv = jtprod_residual!(nlp, w, v, Jtv)

Evaluate `J(w)ᵀ v`, with Zygote.
"""
function NLPModels.jtprod_residual!(
  nlp::AbstractLuxNLSModel,
  w::AbstractVector,
  v::AbstractVector,
  Jtv::AbstractVector,
)
  @lencheck nlp.meta.nvar w Jtv
  @lencheck nlp.nls_meta.nequ v
  increment!(nlp, :neval_jtprod_residual)
  Fx, back = _pullback_residual(nlp, w, nlp.current_training_minibatch)
  _check_residual_length(nlp, Fx)
  ∇r = back(v)[1]
  isnothing(∇r) ? fill!(Jtv, zero(eltype(Jtv))) : (Jtv .= ∇r)
  return Jtv
end

"""
    f = obj(nlp, w)

Evaluate `½‖F(w)‖²` on the current training minibatch without allocating a separate residual buffer.
"""
function NLPModels.obj(nlp::AbstractLuxNLSModel, w::AbstractVector)
  @lencheck nlp.meta.nvar w
  increment!(nlp, :neval_obj)
  r = _check_residual_length(nlp, residual_w(nlp, w, nlp.current_training_minibatch))
  return convert(eltype(w), sum(abs2, r) / 2)
end

"""
    g = grad!(nlp, w, g)

Evaluate `∇f(w) = J(w)ᵀ F(w)` in a single forward and reverse pass.
"""
function NLPModels.grad!(nlp::AbstractLuxNLSModel, w::AbstractVector, g::AbstractVector)
  @lencheck nlp.meta.nvar w g
  increment!(nlp, :neval_grad)
  r, back = _pullback_residual(nlp, w, nlp.current_training_minibatch)
  _check_residual_length(nlp, r)
  ∇f = back(r)[1]
  isnothing(∇f) ? fill!(g, zero(eltype(g))) : (g .= ∇f)
  return g
end

"""
    f, g = objgrad!(nlp, w, g)

Evaluate `½‖F(w)‖²` and `J(w)ᵀ F(w)` in a single forward and reverse pass.
"""
function NLPModels.objgrad!(nlp::AbstractLuxNLSModel, w::AbstractVector, g::AbstractVector)
  @lencheck nlp.meta.nvar w g
  increment!(nlp, :neval_obj)
  increment!(nlp, :neval_grad)
  r, back = _pullback_residual(nlp, w, nlp.current_training_minibatch)
  _check_residual_length(nlp, r)
  ∇f = back(r)[1]
  isnothing(∇f) ? fill!(g, zero(eltype(g))) : (g .= ∇f)
  return convert(eltype(w), sum(abs2, r) / 2), g
end

"""
    rows, cols = jac_structure_residual!(nlp, rows, cols)

Structure of the residual Jacobian, which is dense for a neural network (column-major order).
"""
function NLPModels.jac_structure_residual!(
  nlp::AbstractLuxNLSModel,
  rows::AbstractVector{<:Integer},
  cols::AbstractVector{<:Integer},
)
  @lencheck nlp.nls_meta.nnzj rows cols
  m, n = nlp.nls_meta.nequ, nlp.meta.nvar
  k = 0
  for j = 1:n, i = 1:m
    k += 1
    rows[k] = i
    cols[k] = j
  end
  return rows, cols
end

"""
    vals = jac_coord_residual!(nlp, w, vals)

Entries of the dense residual Jacobian, with ForwardDiff.
Not recommended beyond small CPU networks: prefer subsolvers that only use `J v` and `Jᵀ v`.
"""
function NLPModels.jac_coord_residual!(
  nlp::AbstractLuxNLSModel,
  w::AbstractVector,
  vals::AbstractVector,
)
  @lencheck nlp.meta.nvar w
  @lencheck nlp.nls_meta.nnzj vals
  increment!(nlp, :neval_jac_residual)
  J = _jac_dense_residual(nlp, w, nlp.current_training_minibatch)
  size(J, 1) == nlp.nls_meta.nequ || throw(
    DimensionMismatch(
      "current minibatch produced $(size(J, 1)) residuals, expected nls_meta.nequ = $(nlp.nls_meta.nequ)",
    ),
  )
  vals .= vec(J)
  return vals
end
