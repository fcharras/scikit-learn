- :class:`preprocessing.PowerTransformer` and :func:`preprocessing.power_transform`
  now accept array API compatible inputs, and return an array of the input's
  namespace, device and floating dtype (`float64` or `float32`). Both `method`
  values and `inverse_transform` work under dispatch. The maximum likelihood
  estimate of lambda is computed by a batched search over the features, which
  costs about five times scipy's search on the numpy path at 2000 samples and
  200 features; the price is paid once, in `fit`.
