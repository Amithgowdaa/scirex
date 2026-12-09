<!--
SPDX-FileCopyrightText: 2026 ZenteiQ AiTech Innovations Pvt. Ltd.
SPDX-License-Identifier: CC-BY-4.0
-->

# Changelog

All notable changes to **ScireX** are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Experimental `DeepONet` in `scirex.experimental.deeponet` (Lu et al. 2021): branch
  and trunk MLPs built from `scirex.layers`, query points shared by the batch or given
  per sample. Options: four ways to share the nets between output channels
  (`multi_output`: `split_both`, `split_branch`, `split_trunk`, `independent`; Lu et al.
  2022), sinusoidal features of the query coordinates (`coord_embedding`), residual
  connections, dropout, and custom Flax modules for the branch or trunk (`branch_net`,
  `trunk_net`, for example a CNN branch). `get_model_jax` builds it under the name
  `"deeponet"`.
- Tutorial *Stresses around a hole (Kirsch) with DeepONet*
  (`doc/tutorials/Others/Kirsch_DeepONet.md`, `scripts/tutorials/kirsch_deeponet.py`):
  a solid-mechanics example that maps the traction on the outer circle of a plate with a
  hole to the stress field, with exact data from the Kirsch solution and a check of the
  stress concentration factor of 3.
- `scripts/train.py --rel-l2 per-channel` takes the relative L2 error per output channel
  and averages it, for the loss and the reported error. The default, `pooled`, is the
  1.0.0 behaviour: one norm over all channels, which lets the channel with the largest
  values set both, so a channel of small values can go untrained while the run reports
  a low error. The choice is saved in `metrics.json` and `config.json`, and
  `scripts/predict.py` reports with the run's choice unless `--rel-l2` is given.
- `FNOBlocks` / `FNO` `norm` and `GINO` `fno_norm` accept `"channel_group_norm"` and
  `"channel_batch_norm"`, backed by a new channels-first `GroupNorm` layer and
  `BatchNorm(channel_axis=True)` in `scirex.layers.common.normalization`. These normalise
  over the channel axis: scale and bias (and, for batch norm, the statistics) have
  shape `(out_channels,)` and apply at any resolution. `"group_norm"` and
  `"batch_norm"` are unchanged: they index these by the last spatial axis, so their
  parameters are tied to its size, and released models and checkpoints load as before.

### Fixed

- The optimisers of the AirfRANS, Car-CFD, Cavity, Chip-cooling, Darcy and
  Darcy-physics benchmarks and of six tutorials now pass
  `hyperparam_dtype=jnp.float32` to `optax.inject_hyperparams`, as the other benchmarks
  and tutorials already did. Without it, `inject_hyperparams` gives the constant
  hyperparameters (`b1`, `b2`, `eps`, `weight_decay`) the highest dtype of the
  parameters, complex64 for a model with complex weights. A real weight then got a
  complex update, and JAX warned when casting it back ("Casting from complex to real
  dtypes will soon raise a ValueError"). Models without complex weights (Transolver,
  WNO) train bit-identically. FNO and GINO training differs at the level of float32
  rounding (relative 1e-7 per step), so a model retrained with these scripts is not
  bit-identical to one trained with 1.0.0. Released checkpoints are unaffected.
- `scirex.data.datasets.chipcooling.build_grid_cache` stores a fingerprint of the mesh
  coordinates and fields in the cache and rebuilds it when they differ. The cache name
  only records the sample count and grid size, so a cache built from one dataset was
  returned for another of the same size. Existing caches have no fingerprint and are
  rebuilt once.
- `FNO` raises `ValueError` when an explicit `output_shape` is given together with
  `domain_padding`. The shapes apply to the padded domain, so the final unpad returned
  a wrong size without an error (16 x 16 for `output_shape=(24, 24)` on a 16 x 16 input
  with `domain_padding=0.25`). Without `domain_padding`, `output_shape` is unchanged.
- `FNO` is now version 0.2.0, with a checkpoint upgrade like GINO's. A per-dimension
  `domain_padding` (list or tuple) is now applied, but up to 0.1.0 it never was, so a
  0.1.0 checkpoint that stores one is rebuilt with `domain_padding=0.0` and keeps its
  outputs; a scalar `domain_padding` was applied and is kept. A non-zero per-dimension
  padding is dropped with a `UserWarning`: a checkpoint saved by unreleased development
  code that already applied it, but still wrote version 0.1.0, changes its outputs, and
  should be loaded with `FNO(..., domain_padding=...).load_checkpoint(...)` instead.
- `FNO` and `GINO` checkpoints saved before 0.2.0 with a non-zero `channel_mlp_dropout`
  (`fno_channel_mlp_dropout`) load again, with the rate set to 0 and a warning. The rate
  was never applied, and since it is now rejected such checkpoints failed to load.
- The checkpoint upgrades of `FNO` and `GINO` 0.2.0 also apply to values given
  positionally. A 1.0.0 checkpoint stores positional arguments as a list next to the
  signature default of each parameter, and the upgrade read only the default, so
  `FNO(3, 1, 32, (12, 12), 4, ..., [0.25, 0.25])` was rebuilt with the per-dimension
  padding applied (different outputs) and a positional non-zero `channel_mlp_dropout`
  still failed to load. `from_checkpoint` now names the positional values before the
  upgrade runs.
- `GINO` with `fno_domain_padding` and `fno_resolution_scaling_factor` unpads the latent
  grid with the total scaling of all the FNO blocks per dimension, as `FNO` does. It
  used the per-layer factor, so the latent grid came back at a wrong size (28 x 28
  instead of 32 x 32 for an 8 x 8 grid, factor 2 and two layers), and a per-layer factor
  list such as `[2, 1, 1]` failed at setup.
- `validate_scaling_factor` accepts per-layer factors whose inner lists Flax stored as
  tuples. It returned None for them, so `FNO(resolution_scaling_factor=[[2, 1], [0.5,
  1.5]])` failed with `'NoneType' object is not subscriptable`.
- `validate_scaling_factor` (used by `FNO`, `FNOBlocks`, `GINO`, `SpectralConv` and
  `DomainPadding`) now raises a `ValueError` naming the problem for a per-layer factor
  whose length differs from `n_layers` (`FNO(n_layers=3, resolution_scaling_factor=[2,
  1])`), a nested entry without one factor per dimension, or a nested entry that is not
  numeric. These passed validation and failed later with an `IndexError`, or returned
  None. NumPy scalars such as `np.int64(2)` are now accepted as factors.
- `SpectralConv` on real data upsampled from an odd grid to an even one keeps the
  imaginary part of the input's highest frequency. It was zeroed as if it were the
  output's Nyquist frequency, so the output was not the band-limited interpolation of
  the same-resolution output (error 8e-2 for 9 -> 18 points); it now matches it.
- Documentation: `GINO` documents `fno_in_channels` and that `gno_radius`,
  `gno_coord_embed_dim` and `gno_pos_embed_type` are not used (the theory guide now names
  `in_gno_radius` / `out_gno_radius`); `WNO` documents that an `int` padding is a number
  of points and a `float` a fraction of the grid; the AirfRANS `surf` field is described
  as the nodes within 1e-5 of the airfoil, not the wall nodes alone.
- `T3Galerkin.element_gradient` returned the negative gradient on clockwise triangles, which
  includes every triangle of `build_grid_aligned_t3_mesh`, because it divided by the unsigned
  area. It now uses the signed determinant. The T3 energy and `t3_weak_residual` are unchanged.
- `DarcyEqnLoss` evaluation through the Trainer (`eval_batch_loss` and
  `finalize_eval_metric`) now gives the RMS residual over all samples and grid points, the
  value `__call__` returns with `reduction="mean"`. It previously omitted the division by the
  number of grid points, so it grew with the resolution. Values logged before this fix are
  larger by a factor of `sqrt(n_x * n_y)`.
- `FNOBlocks`, `FNO` and `GINO` now raise `ValueError` for a non-zero
  `channel_mlp_dropout` (`fno_channel_mlp_dropout` for GINO). The channel MLPs were
  always called without a training flag and none of these models takes one or a dropout
  RNG, so the rate was accepted and dropout never applied. A model built with 0 (the
  default, and the value of every config and released checkpoint) is unchanged.
- `WNO` with `padding_side="symmetric"` now crops the padded output back to the original
  region (`[pad, pad + n)` on each axis) instead of `[0, n)`, which shifted the output by
  `pad` points and dropped the last `pad` points. `padding_side="end"` is unchanged.
- `BaseModel` stores constructor arguments given positionally under their parameter
  names, so a model's stored config, and its checkpoint, are the same whether it was
  built positionally or by keyword. Before, the signature default was also recorded for
  each such parameter: `FNO(1, 1, 8, (4, 4)).save_checkpoint(...)` failed with
  `TypeError: can not serialize 'property' object` (the default of `n_modes`), and a
  defaulted parameter given positionally, such as `n_layers` in `FNO(1, 1, 8, (4, 4), 2)`,
  was stored twice, so `from_checkpoint` could not rebuild the model. Keyword-built
  models store the same config as before, and their checkpoints load unchanged.
  Checkpoints already written for such models, e.g. `WNO(1, 1, 8, 2, 2, (16, 16), "haar")`,
  now load with the positional value (`wavelet="haar"`), and too many positional
  arguments raise a `TypeError` naming the model.
- `GINO.precompute_neighbors` with `gno_weighting_function` set no longer stores squared
  distances (`weights`) in `neighbors_in`; only `neighbors_out` carries them, since only
  the output GNO has a weighting function. `IntegralTransform` now ignores a `weights`
  entry in `neighbors` when it has no `weighting_fn`. Previously the input GNO, which has
  no weighting function, multiplied each kernel term by the squared distance and summed
  instead of averaging over the neighbourhood. Models without `gno_weighting_function`,
  which include every released benchmark, are unchanged.
- `native_neighbor_search` now returns the correct `neighbors_index`: the data index of
  every neighbour, query by query. It previously returned a wrong list of the right length
  (for four collinear points one unit apart and radius 1.1, `[0, 1, 2, 1, 2, 3, 0, 0, 0, 0]`
  instead of `[0, 1, 0, 1, 2, 1, 2, 3, 2, 3]`); `neighbors_row_splits` and `weights` were
  correct. `NeighborSearch`, `kdtree_neighbor_search` and the benchmarks use other
  searches and are unaffected.
- `NeighborSearch`, `native_neighbor_search`, `native_neighbor_search_chunked` and
  `native_neighbor_search_chunked_optimized` no longer warn "Explicitly requested dtype
  int64 ... will be truncated to dtype int32" on every call. Without `jax_enable_x64`
  they return int32 indices, as before but without asking for int64; with it, int64.
  The docstrings now say so. Results are unchanged.
- `PTDataset` (and `DarcyDataset`, `NavierStokesDataset`) with `channels_squeezed=True`
  now applies `input_subsampling_rate` / `output_subsampling_rate` to every spatial axis.
  The spatial rank was taken from the stored array before the channel axis was added,
  so an int rate of 2 on 16×16 data gave 8×16 instead of 8×8, and a per-axis list such as
  `[2, 2]` was rejected. Per-axis rates may now also be given as a tuple. Loading without
  subsampling (the default) and data stored with an explicit channel axis are unchanged.
- `IncrementalDataProcessor.postprocess` no longer inverse-transforms the target `y` in
  evaluation. `preprocess` normalises `y` only in training, so the evaluation target was
  de-normalised a second time (mean 10, std 2: a true value of 12 was returned as 34),
  and evaluation losses compared the decoded prediction against a wrong target. It now
  matches `DefaultDataProcessor`: only the model output is decoded. As in
  `DefaultDataProcessor`, `postprocess` called without `training` now follows the
  processor's `training` attribute, which starts as `True`. The `Trainer` sets it to
  `False` for evaluation and calls `postprocess(out, sample)`, so its evaluation now
  decodes the output instead of comparing it, still normalised, against the physical
  target (before, the attribute was not set at construction and `preprocess` raised an
  `AttributeError` unless the user set it). Training is unchanged.
- `MeshDataModule` (and `CarCFDDatasetjax`) now handles a mesh whose signed-distance
  computation fails correctly. Such a mesh is skipped, but the attributes of the later
  meshes were then read into the wrong samples by their original position (or raised an
  `IndexError`), and the training split was shortened by the number of all skipped
  meshes, so a skipped test mesh moved the last training mesh into the test split.
  Attributes now follow the surviving meshes and only skipped training meshes shorten
  the training split. Loading is unchanged when every mesh computes its distances, as
  for the released Car-CFD data.
- `SpectralConv` with `complex_data=True` (and `FNOBlocks` / `FNO` with it) now keeps
  the centred band of `n` frequencies, `-(n // 2)` to `(n - 1) // 2`, on every axis.
  Before, the last axis was shifted but sliced from its start, so it kept the most
  negative frequencies, and the inverse transform did not undo the shift; in 1D no axis
  was shifted, so the negative frequencies were dropped. Real-valued data is unchanged.
  Weights trained with `complex_data=True` were fitted to the wrong frequencies and need
  retraining; no released model uses complex data.
- Documentation of `adamw_cx` and `scale_by_adam_cx`: the docstrings and the guides
  said the optimiser matches PyTorch and updates real weights exactly as AdamW. Its
  Adam step is that of neuraloperator's AdamW (from Hugging Face transformers): `eps` is
  added to the square root of the uncorrected second moment and the bias correction is
  folded into the step size, `sqrt(bc2) / bc1 * m / (sqrt(v) + eps)`, where
  `torch.optim.AdamW` and `optax.adamw` use `(m / bc1) / (sqrt(v / bc2) + eps)`. The
  updates differ for gradients up to a few hundred times `eps` in the first steps (at
  step 1, a gradient of 30 `eps` gets about half of the `optax.adamw` update) and for
  gradients of the order of `eps` after a few thousand steps. For complex weights the
  second moment is one `|g|²` per entry, where `torch.optim.AdamW` treats real and
  imaginary parts as separate parameters. The weight decay is computed from the
  parameters before the step, as in `torch.optim.AdamW`, where neuraloperator applies it
  after the Adam step. The docstrings, `doc/user_guide/complex_optimisers.md` and the
  tutorials now state this. The optimiser itself is unchanged.
- `H1Loss` docstring: it now states that the finite differences use the spacing
  `measure / n`, the spacing of a periodic grid. With `periodic_in_* = False` on a grid
  whose `n` points include both end points, this makes the derivatives `n / (n - 1)`
  times the node-spacing ones (1.067 at `n = 16`), a convention inherited from
  neuraloperator. The note shows how to get the node spacing `L / (n - 1)` by passing
  `measure = L * n / (n - 1)` or `quadrature = L / (n - 1)`. The loss is unchanged.
- `doc/user_guide/use_on_your_data.md` and the `scripts/train.py` error for samples of
  different shapes recommended padding meshes to one number of points. `scripts/train.py`
  has no mask, so padded points enter the normalisation statistics, the coordinate
  range, the training loss and the reported test error. The guide now says so and
  recommends subsampling every mesh to the same number of points or interpolating onto
  common points, or a custom one-sample-per-step loop as in the AirfRANS benchmark.
- Chip-cooling benchmark page and tutorials: the training curves (`error_curve.png`)
  were presented next to the per-sample metrics without saying how they differ. Each
  curve point is the mean over the epoch's minibatches of the relative L2 pooled over
  each minibatch, in standardised units, with batch size 8 (FNO, WNO), 4 (Transolver)
  or 1 (GINO); the tables report the per-sample relative L2 in kelvin from `infer.py`.
  The captions now state this, and the benchmark page shows that the change of units
  accounts for most of the gap (0.0035 standardized against 0.041% in kelvin for FNO).
  Figures and reported numbers are unchanged.
- `GINO` now applies `fno_domain_padding`: the latent grid is zero-padded by that
  fraction on each side before the FNO blocks and cropped back after them, as `FNO` does
  with `domain_padding`. The field was previously accepted and never read, so every GINO
  ran unpadded. Its default, and that of `GINOConfig` (and so `GINOSmall3d`), changes from
  0.125 to 0.0, the architecture that was actually run, so released checkpoints and
  benchmark configurations keep their outputs. `GINO._version` becomes 0.2.0, and
  `from_checkpoint` rebuilds a GINO checkpoint saved by an earlier version with
  `fno_domain_padding=0.0`, whatever value its metadata stores. Loading such a
  checkpoint logs "Checkpoint saved for version 0.1.0 of model gino but current code is
  version 0.2.0"; the warning is expected and harmless here, since the checkpoint is
  upgraded automatically. `scripts/predict.py` now predicts with the model that
  `from_checkpoint` returns, so it gets the same upgrade. A model built any other way
  takes its stored kwargs as given, so a saved configuration (for example a
  `GINOSmall3d().to_dict()` written to YAML or JSON by 1.0.0) that lists
  `fno_domain_padding: 0.125` should be changed to `0.0` to reproduce a pre-0.2.0 model.
- `FNO` now applies a per-dimension `domain_padding` such as `[0.2, 0.2]` or `(0.2, 0.2)`.
  Flax stores a list field as a tuple and `FNO` checked only for a list, so any
  per-dimension value gave no padding; only a scalar fraction worked. Scalar and `None`
  values are unchanged.
- `SpectralConv` with `resolution_scaling_factor` or `output_shape` now zero-pads or crops
  the centred (fftshift-ed) axes of the spectrum about the zero frequency before the
  inverse FFT. The inverse FFT used to pad or truncate them at their end, so on every
  centred axis (every axis but the last for real data, every axis for complex data) a
  negative frequency -k landed at +(N - k) when upsampling and was dropped when
  downsampling (cos(2πx) upsampled from 32 to 64 points had an error of
  0.995). A field of kept modes now comes out exactly, sampled on the new grid.
- `SpectralConv` on a grid coarser than `n_modes` (or with `n_modes < max_n_modes`) now
  uses the weight rows of the frequencies it keeps, starting at row
  `max_modes // 2 - kept // 2`. With an even `max_modes` and an odd number of kept
  modes it used the rows one frequency lower (gain 3 instead of 4 for `n_modes=8` on 5
  points).
- `DomainPadding.unpad` with a resolution scaling factor now returns the rescaled
  original size, cropped centred. It used to estimate the size as
  `s / (1 + 2 * padding * factor)`, so 64 points padded by 0.25 and upsampled by 2 came
  back as 96 points from index 8 instead of 128 from index 0. A new `output_shape`
  argument crops to a given shape. `FNO` passes the shape its layers give the unpadded
  input, rounded per layer, and gives `DomainPadding` the total scaling of all its
  layers instead of the per-layer factor. `FNO(resolution_scaling_factor=2,
  domain_padding=0.25)` on 32 x 32 now returns 64 x 64 instead of 48 x 48, and
  non-integer factors give the unpadded size (two layers of 0.5 with
  `domain_padding=0.1` on 16 x 16 return 4 x 4 instead of 5 x 5).
- `resample` on one or two axes now interpolates with `align_corners=True`, as its
  comment stated and as `F.interpolate(..., align_corners=True)` does (linear in 1D,
  bicubic in 2D, no antialiasing), on the axes it is given. It used the half-pixel
  convention with antialiasing, so a linear ramp on 5 points upsampled to 9 came out as
  `[0, 0.028, 0.167, ...]` instead of `[0, 0.125, 0.25, ...]`, and it resampled the last
  axes whatever `axis` was (`iterative_resample` over axes `[-2, -1]` now scales both).
  It is used by the skip connection of `FNOBlocks` when the resolution changes.

  These four fixes change the outputs of a model that changes resolution. A checkpoint
  saved by 1.0.0 with a `resolution_scaling_factor` other than 1 gives different outputs
  and has no upgrade path: in a test, FNO checkpoints saved by 1.0.0 with factors
  `[1, 2]`, `2` and `0.5` differed from their 1.0.0 outputs by up to 0.04 to 0.13, the
  size of the outputs themselves. Their weights were fitted to the old resampling, so
  retrain such models or keep using 1.0.0 for them. The same holds for a model run with
  `output_shape`, on a grid coarser than `n_modes`, or with `n_modes < max_n_modes`.
  A model with none of these gives bit-identical outputs; this includes every released
  benchmark model run at its benchmark resolution.

- `UnitGaussianNormalizer` with a `mask` now computes the statistics of the entries where
  the mask is non-zero only, the convention stated in its docstring and in
  neuraloperator. Before, it zeroed the entries where `mask == 1` and counted them as the
  valid ones, reduced over the given axes minus the batch axis, and took the std of the
  unmasked data, so padded data with valid values 1 to 5 gave the mean
  `[0 0 0 333.3 333.3 333.3]` (shape `(1, 6)`) instead of 3. The mean, std and element
  count are now reduced over `axis` including the batch axis, have the shape of the
  unmasked statistics, and the std is the population std of the included entries,
  computed in two passes as without a mask. A statistic with no included entries gets
  mean 0 and std 0 instead of NaN. Normalizers without a mask are unchanged; no released
  benchmark uses a mask.
- `UnitGaussianNormalizer.partial_fit` (and `from_dataset`, which uses it) now returns the
  population std (ddof 0), the same as `fit`, so fitting the data in one or several
  batches gives the same statistics. Before, it multiplied the std by `n / (n - 1)`
  instead of the variance, which is neither the population nor the sample std; with
  20 values the std came out 5.3% above that of `fit`. For the Car-CFD pressure
  normaliser, fitted on about 2.2 million values, the std changes by a factor
  1 - 4.4e-7, and no reported result changes. The batches are now merged through their
  centred second moments, which keeps the std precise when the mean is large compared
  with the std; for float32 data with std 1.0 and mean 1e4 the old merge returned 2.8.
- `scirex.data.datasets.shapenet_car_drag.load_surface_mesh` returns the file's points
  and quads in file order. It used `vtkDataSetSurfaceFilter`, which drops the points no
  quad uses and renumbers the rest. Every ShapeNetCar `quadpress_smpl.vtk` has 96 such
  points, so per-point arrays in file order, such as the surface pressure, were drawn on
  the wrong vertices: the surface contours and VTK exports of
  `scripts/benchmarks/shapenetcar/infer.py` and `scripts/benchmarks/make_figures.py` had
  scrambled colours. A ShapeNetCar mesh now has 3682 points instead of 3586; the quads
  describe the same surface. The scores were not affected. The unused points form a box
  about twice the size of the car, so the surface plots now take their axis limits from
  the points the faces use, and the car is not drawn at half size.
- The ShapeNetCar surface-pressure contours in the documentation are redrawn with the
  fixed `load_surface_mesh`; the published ones had scrambled colours. The GINO and GIWO
  results in the documentation now come from the checkpoints published on Hugging Face
  (`zenteiq-ai/scirex-gino-shapenetcar`, `zenteiq-ai/scirex-giwo-shapenetcar`). They are
  a later training run of the same configuration; the 1.0.0 pages reported an earlier one.
  GINO: volume relative L2 0.0731 (was 0.0730), surface 0.2167 (0.2149), drag error
  0.0789 (0.0779), drag correlation 0.6497 (0.6685). GIWO: 0.0690 (0.0696), 0.2015
  (0.2018), 0.0705 (0.0660), 0.7821 (0.7870). The ranking of the models is unchanged,
  and Transolver's results and the released weights are unchanged.
- `doc/benchmarks/checkpoint_inventory.csv` and `checkpoint_inventory.sha256` are
  regenerated for those two checkpoints: the file hashes, training commit and date now
  describe the Hugging Face runs. The duplicate `airfrans/gino/table3_500ep` entry, a
  copy of `airfrans/data_driven/gino/table3_500ep` with the same hashes, is removed.
- `scripts/benchmarks/make_figures.py summary` draws the experimental GIWO next to GINO
  for the problems with a GIWO page (ShapeNetCar and Car-CFD), as `comparison.md`
  describes, and titles the ShapeNetCar bars "Car-Design-ShapeNetCar" again. The
  redrawn ShapeNetCar bars had lost the GIWO bar; the Car-CFD ones now redraw unchanged.
- `scripts/benchmarks/airfrans/infer.py --checkpoint <dir> --run gino` scores that GINO
  checkpoint. It exited with "cannot tell which run" because GINO is not in
  `_config.RUNS`, and a named run skipped the GINO evaluation.

## [1.0.0] - 2026-11-12

First release of ScireX: a JAX/Flax library of neural operators for scientific machine
learning, succeeding the original [SciREX](https://github.com/zenteiq-sciml/SciREX) research
framework (a separate project from the AiREX Lab at IISc). It has a defined public API: the
stable names, the three stability tiers, the versioning rules and the deprecation policy are
in [`doc/dev_guide/api_policy.md`](doc/dev_guide/api_policy.md), and the public names are
listed in the [API reference](doc/api/index.md).

### Highlights

- **Models:** FNO, WNO, GINO and Transolver in pure JAX/Flax, plus the experimental GIWO.
- **Physics-informed training:** the finite-element Ritz-energy loss (`Q4Galerkin`), which
  trains a model without labelled solutions. Equation-residual losses are experimental
  (`scirex.experimental`).
- **Benchmarks:** Darcy flow (data-driven and physics-only), pipe flow, 2D Navier-Stokes,
  lid-driven cavity, chip cooling, AirfRANS, ShapeNetCar and Car-CFD, at a matched parameter
  budget, with write-ups, dataset guides and the commands to reproduce each result.
- **Checkpoints:** the trained benchmark checkpoints are on Hugging Face, one repository per
  checkpoint (`zenteiq-ai/scirex-<model>-<problem>`). Lid-driven cavity has none because its
  data is not public.
- **Your own data:** `scripts/train.py` and `scripts/predict.py` train and run any of the four
  models on your own data in one command (see the *Use It* page).
- **Install and check:** pip (CPU, CUDA 12, TPU), Docker and source installs, with
  `python -m scirex.info` and `scripts/dev/check_platform.sh` to check a machine.
- **Documentation and tooling:** an MkDocs site with the API reference, theory guides and
  developer guides; hyperparameter tuning with Optuna and MLflow (`scirex.experimental.tuning`);
  Flax-native checkpointing and Weights & Biases logging; CI on Python 3.10, 3.11 and 3.12.

### Deprecated

These names still work and emit a `DeprecationWarning`. They are removed in 1.2.0 at the earliest.

| Name | Use instead |
|---|---|
| `scirex.training.append_grid_nhwc`, `append_grid_nwc`, `create_train_state`, `make_schedule`, `per_frame_relative_l2`, `plot_loss_curves`, `relative_l2_sum`, `resolve_dtype`, `write_metrics` | Not public API. They live in `scirex._internal.wno_train_utils` |
| `scirex.losses.ADDiff`, `AdvectionTerm`, `AdvectionTermAD`, `BatchedVariableCoefficientGalerkinResidualLossT3`, `BatchedVariableCoefficientGalerkinResidualLossT6`, `DarcyHybridLossGINO`, `DiffusionTermAD`, `DivergenceTerm`, `FourierDiff`, `GradientTerm`, `NavierStokesEqnLoss`, `PDEResidualLoss`, `ReactionTerm`, `ReactionTermAD`, `SourceTermAD`, `T3Galerkin`, `T6Galerkin`, `TransientTerm` | Experimental. Import them from `scirex.experimental.losses` |
| `scirex.training.SimpleDataLoader`, `Trainer`, `load_training_state`, `save_training_state` | Experimental. Import them from `scirex.experimental.training` |
| Module paths `scirex.data.web_utils`, `scirex.layers.common.einsum_utils`, `scirex.layers.common.segment_csr`, `scirex.training.torch_setup`, `scirex.training.trainer`, `scirex.training.training_state`, `scirex.training.wno_train_utils`, `scirex.distributed`, `scirex.geometry`, `scirex.training.patching`, `scirex.tuning`, `scirex.config.distributed`, `scirex.models.giwo` | The modules moved to `scirex._internal.*` (private) and `scirex.experimental.*`. The old path still imports the same module |

### Known limitations

- The tensor-GaLore projector (`scirex.training.optim`, not part of the stable API) cannot use
  `jax.checkpoint` or a warm restart with Tucker factors, because they call non-JAX TensorLy
  functions. Three tests mark this as an expected failure (`xfail`, six runs on CPU and GPU).
- `MeshDataModule` normalisation divides by `max - min`; a feature that is constant over the data
  gives a `RuntimeWarning` and NaN values.
- VTK 9.6 deprecates `GetData` on cell arrays. The AirfRANS loaders still use it and emit a
  `DeprecationWarning`. The `benchmark` extra allows `vtk>=9.0` with no upper bound, so a later
  VTK release may remove the method.
- Plain `optax` optimizers (e.g. `optax.adamw`) do not raise on complex-valued parameters; they
  run without error but update the imaginary parts in the wrong direction (see
  `scirex.training.optim.adamw_cx`, which handles this correctly). Nothing currently guards
  against building a plain-Optax optimizer over complex parameters by mistake.

[1.0.0]: https://github.com/zenteiq-research/scirex/releases/tag/v1.0.0
