- :class:`preprocessing.PowerTransformer` and :func:`preprocessing.power_transform`
  now accept array API compatible inputs, and return an array of the input's
  namespace, device and floating dtype (`float64` or `float32`). Both `method`
  values and `inverse_transform` work under dispatch. The maximum likelihood
  estimate of lambda comes from a batched search over the features, run once in
  `fit`; at 2000 samples and 200 features it takes about as long as scipy's
  per-feature search on the numpy path. A feature whose spread falls inside the
  error bound of the two-pass variance keeps lambda 1 under `yeo-johnson`;
  under `box-cox`, a feature whose values are all equal raises `ValueError`,
  while a feature that differs between rows is fitted by the search like any
  other. A nearly constant feature that passes the bound keeps its maximum
  likelihood estimate, which on that flat likelihood can be a large value that
  maps the feature to a near-constant.
