const AbstractLuxModel = Union{AbstractLuxNLPModel, AbstractLuxNLSModel}

"""
    reset_minibatch_train!(nlp)

Select the first training minibatch of `nlp`.
"""
function reset_minibatch_train!(nlp::AbstractLuxModel)
  next = iterate(nlp.training_minibatch_iterator)
  next === nothing && error("train data is empty")
  batch, nlp.current_training_minibatch_status = next
  nlp.current_training_minibatch = nlp.device(batch)
  return nlp
end

"""
    minibatch_next_train!(nlp)

Select the next training minibatch of `nlp`.
Return `false` at the end of the iterator, after selecting its first minibatch again,
and `true` otherwise.
"""
function minibatch_next_train!(nlp::AbstractLuxModel)
  next = iterate(nlp.training_minibatch_iterator, nlp.current_training_minibatch_status)
  if next === nothing
    reset_minibatch_train!(nlp)
    return false
  end
  batch, nlp.current_training_minibatch_status = next
  nlp.current_training_minibatch = nlp.device(batch)
  return true
end

"""
    reset_minibatch_test!(nlp)

Select the first test minibatch of `nlp`.
"""
function reset_minibatch_test!(nlp::AbstractLuxModel)
  next = iterate(nlp.test_minibatch_iterator)
  next === nothing && error("test data is empty")
  batch, nlp.current_test_minibatch_status = next
  nlp.current_test_minibatch = nlp.device(batch)
  return nlp
end

"""
    minibatch_next_test!(nlp)

Select the next test minibatch of `nlp`.
Return `false` at the end of the iterator, after selecting its first minibatch again,
and `true` otherwise.
"""
function minibatch_next_test!(nlp::AbstractLuxModel)
  next = iterate(nlp.test_minibatch_iterator, nlp.current_test_minibatch_status)
  if next === nothing
    reset_minibatch_test!(nlp)
    return false
  end
  batch, nlp.current_test_minibatch_status = next
  nlp.current_test_minibatch = nlp.device(batch)
  return true
end

"""
    update_state!(nlp, w, x = first(nlp.current_training_minibatch))

Run a forward pass of `nlp.model` on input `x` with parameters `w` and update `nlp.st` in place.
Useful for networks containing stateful layers such as `BatchNorm` (running statistics) or
`Dropout` (RNG state) when advancing minibatches at accepted iterates.
"""
function update_state!(
  nlp::AbstractLuxModel,
  w::AbstractVector,
  x = first(nlp.current_training_minibatch),
)
  @lencheck nlp.meta.nvar w
  ps = ComponentArray(w, nlp.ps_axes)
  _, nlp.st = nlp.model(x, ps, nlp.st)
  return nlp
end

"""
    accuracy(nlp, w; data_loader = nlp.test_minibatch_iterator)

Fraction of the samples of `data_loader` whose largest output matches the largest entry of
the (one-hot) label `y` (with at least 2 classes along dimension 1).
"""
function accuracy(
  nlp::AbstractLuxModel,
  w::AbstractVector;
  data_loader = nlp.test_minibatch_iterator,
)
  @lencheck nlp.meta.nvar w
  ps = ComponentArray(w, nlp.ps_axes)
  st = Lux.testmode(nlp.st)
  correct, total = 0, 0
  for batch in data_loader
    x, y = nlp.device(batch)
    size(y, 1) ≥ 2 || throw(
      ArgumentError(
        "accuracy expects one-hot targets with at least 2 classes (got size(y, 1) = $(size(y, 1)))",
      ),
    )
    ŷ, _ = nlp.model(x, ps, st)
    correct += sum(argmax(ŷ; dims = 1) .== argmax(y; dims = 1))
    total += size(y, 2)
  end
  total > 0 || throw(ArgumentError("data_loader is empty"))
  return correct / total
end
