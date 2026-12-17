- :class:`preprocessing.PowerTransformer` and :func:`preprocessing.power_transform`
  now accept array API compatible inputs, and return an array of the input's
  namespace, device and floating dtype (`float64` or `float32`). Both `method`
  values and `inverse_transform` work under dispatch. The maximum likelihood
  estimate of lambda comes from a batched search over the features, run once in
  `fit`; at 2000 samples and 200 features it takes about as long as scipy's
  per-feature search on the numpy path.
