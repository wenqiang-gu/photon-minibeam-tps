# Saved results, dose grids and MATLAB

[Main guide](../README.md) · [MATLAB utility guide](../matlab/README.md)

## Dose scorer statistics

New water and patient jobs report `Sum` and `Histories` by default. Set
`TOPAS_FULL_STATISTICS = True` before preparing a project to also report
`Mean` and `Standard_Deviation`. Added batches inherit the saved job parameters.
Collection accepts both CSV layouts and normalizes dose using the saved history
denominator. A single compact batch supports dose only. A full CSV preserves the per-history
standard deviation. For one full batch, collect saves the per-column variance of
the normalized dose estimate in `variance_of_mean.npz`. For independent-primary
normalization, forward also saves `dose_std_error_dose_grid.mha`. With multiple completed
equal-history batches the collector estimates voxel variance from batch variation.

## Collect or forward independently

```sh
python patient_workflow.py collect --project projects/my-patient
python patient_workflow.py forward --project projects/my-patient
# The same stages are available in water_phantom.py.
```

Both stages read the saved manifest or study index. They do not import original
DICOM, regenerate steering, open original phase-space files, or use current geometry
settings. A study's setup discovery comes from `study.json`, not current arrays.
`forward` can run without `collect`; it reads CSV columns and sums them without
retaining the full sparse matrix. Explicit exposure weights remain active settings.

Validation covers supported schema/normalization, manifest integrity, bundled hashes,
job identities, planning snapshot associations, and CSV scorer fingerprints, grids,
units, histories, statistics, duplicate bins and completeness. Malformed results fail rather than becoming zero dose. Missing jobs exclude their
entire batch; collection requires at least one completed batch (see below). Hash receipts protect new planning
snapshots; legacy unhashed snapshots get structural checks and an integrity notice.
Implementation-version differences are recorded rather than alone blocking collection.

Derived dose/report outputs are written atomically. Preparation snapshots, inputs,
manifest and CSVs remain unchanged. Study collection updates collection status while
preserving preparation records. MATLAB-empty optional optimization/sequencing fields
are not missing beamlets; unselected beamlets are absent from steering.

## Outputs and normalization

| File under `derived/` | Contents |
|---|---|
| `steering.mat` | Prepared native `ct`, `cst`, `pln`, `stf`, resolved `beam_geometry`, plus applicable crop/column metadata. |
| `planning_snapshot.json` | Snapshot hash and bundle association. |
| `result.mat` | Saved planning variables plus calculated native sparse `dij`. |
| `collect_metadata.json` | Collection status, normalization, integrity and warning information. |
| `variance_of_mean.npz` | Per-column dose variance information in native array order. |
| `dose_scoring_grid.mha` | Weighted forward dose on the saved scoring grid. |
| `dose.mha` | Dose reconstructed on the original CT grid. |
| `dose_coverage.mha` | CT-grid scoring coverage, distinguishing unscored space from zero dose. |
| `forward_metadata.json` | Weights, units, diagnostics and plot records. |
| `indexing.md` | Run-specific indexing guide, dimensions, column associations and examples. |
| `dose_beam_001.png`, etc. | Forward beam-view plots, one per saved beam. |

Additional uncertainty files depend on the source convention. Point-source columns
are Gy per primary photon, weighted by photon counts. Phase-space columns are Gy per
original accelerator history, weighted by original-history exposure. Empty histories
belong in the normalization denominator. Neither convention implies MU calibration.
Do not divide again by particle count or summed statistical weights.

Patient `FORWARD_WEIGHT_PER_BIXEL` accepts a scalar or vector in **saved column/job
order**, including combined mode despite the historical name. Water `FORWARD_WEIGHT`
applies to its aggregate field. A scalar is broadcast to saved columns.

Separate mode has one column per bixel. Combined mode has one aggregate column per
beam and explicit `column_mapping` membership. It cannot supply individually weighted
member-bixel doses for later FMO. Use separate jobs if individual fluence variables
are needed. Each study setup's numbering starts independently.

Per-column statistics use the scorer's sums, standard deviations and validated
represented histories. Shared phase-space histories create correlations across
columns; combined forward standard errors are withheld where covariance is unavailable.
Reported statistical uncertainty does not include missing scored energy or model error.

## MATLAB indexing and grids

Use distinct loading variables:

```matlab
planning = load('steering.mat');
result = load('result.mat');
D = result.dij.physicalDose{1};  % nominal scenario; sparse voxel-by-column matrix
w = ones(size(D, 2), 1);       % replace with the required exposure in saved units
doseVector = D * w;
```

`ct` and `cst` retain the original planning CT resolution and extent. Matrix rows use
`dij.doseGrid`, which may be cropped or finer/coarser. MATLAB dose cubes are `[Y,X,Z]`
with 1-based column-major voxel indexing:

```matlab
dimsXYZ = double(result.dij.doseGrid.dimensions(:)');
doseCube = reshape(full(doseVector), dimsXYZ([2 1 3]));
j = 1;
beamletCube = reshape(full(D(:,j)), dimsXYZ([2 1 3]));
row = sub2ind(dimsXYZ([2 1 3]), iy, ix, iz);
```

Consult the generated `indexing.md` for actual saved fields, grids and associations.
Native serializers perform voxel permutations; exported separate-mode `beamNum`,
`rayNum` and `bixelNum` labels are corrected to 1-based values without modifying native
objects. `rayNum` is local to its beam and `bixelNum` local to its ray, not the global
matrix column. Combined columns use aggregate labels and `column_mapping`; do not
interpret their sentinel ray/bixel values as an individual ray.

`stf` is standard native MATLAB steering; hardware lives separately in `beam_geometry`
and is associated by current 1-based beam order. No edited-MATLAB steering importer is
provided. `crop_metadata` records original retained X/Y/Z ranges as zero-based,
stop-exclusive indices and the planning/transport/dose grids. Cropped-away dose bins
have no matrix rows; original CT/structure voxels are still present.

To map a named ROI to the dose grid, use `matlab/roi_on_dose_grid.m` and the example
`matlab/dose_optimization_example.m`. They map original structure indices through
physical coordinates with nearest-neighbor masks and report coverage. `find(roiMask)`
returns MATLAB linear dose-grid indices; original `cst` indices cannot directly index
a different scoring grid. Intentionally clipped ROIs have incomplete coverage, which
is reported rather than silently assigned full coverage.

`matlab/visualize_dose_check.m` overlays CT, dose, original ROI and mapped ROI on three
reference **slices**, not maximum projections. It supports separate and combined
results with appropriate column weights; see its help and the MATLAB guide. The
native pyRadPlan 0.5.0 square-transverse export restriction remains enforced.

## Images, coordinates and warnings

MHA is a medical image format readable by SimpleITK or image viewers. Its origin,
spacing and direction encode physical LPS placement. SimpleITK's NumPy view is
`[Z,Y,X]`, zero-based, different from MATLAB cube ordering. Preserve image metadata
when viewing or resampling; a NumPy index alone is not a physical coordinate.

Forward figures use each beam's own weighted dose, resampled into its transverse
U/V and depth frame. They show maximum dose through the combined selected-target
depth extent, including dose outside the target shape within that slab. Water uses
the whole WATER depth. Background CT is the reference slice nearest the saved
isocenter; contours are projected target outlines. Cyan dots mark all selected bixel
centers, including zero-weight members; a larger cyan plus marks isocenter.

Plots share a linear inferno scale, no positive-dose threshold and no gamma correction.
Physical scales are equal. Coarse-grid coverage is respected and saved dose arrays are
not modified by display resampling. Missing targets, differing source units and scorer
warnings are annotated. Plot failures are reported while preserving completed dose.
The old three-plane `dose_projections.png` renderer is retired; existing image files
are left in place and are not refreshed.

The recognized TOPAS invalid-voxel/unscored-step warning may pass collection only
when its warning block is complete and consistent. For each affected job the program
prints the CSV path, original warning, unscored-step count, unscored MeV, histories
and normalization, and saves structured diagnostics and a review-required notice.
The outcome is “completed with scorer warnings; validity requires user review.”
No lost-dose percentage or validity claim is inferred. Unknown warnings, unexpected
filtering and malformed results still fail.

## Unrestricted phase-space results

`phase_space_selection` in MATLAB and collection/forward metadata records `field`,
`all_forward`, `outside_field`, or `not_applicable` for point sources. Legacy phase-space projects
without this field retain their original field-selection meaning.

In `all_forward`, one matrix column represents a whole-source beam dose, including
particles outside the planning bixels. `column_mapping.members` preserves steering
associations for reference; it does not partition that column's incident fluence.
Bixel dots in beam plots are labeled as planning reference positions. The same
selected-target depth slab is used for projection, so these figures can omit dose
outside that slab; inspect the full scoring-grid dose for peripheral contributions.

In `outside_field`, each column is the outside-field incident-particle contribution
for one beam. Its listed bixels define the excluded union, not contributing dose
columns. Collection, batch averaging and exposure weights retain the same original-
history convention. Compare all three modes with matching exposures; do not
independently normalize them to measurements when checking dose additivity.

## Collection speed and progress

Both collect and forward parse CSVs in bounded chunks of about 100,000 rows and
validate the numeric columns with array operations. Every bin, including zero-dose
bins and zero-weight jobs, is still checked for completeness, duplicates, valid
coordinates, histories and consistent statistics. Existing CSV files need no
conversion or new simulation.

Jobs are read sequentially. The terminal shows each job's index, ID, path and file
size, throttled bin progress for long files, and elapsed time at completion.
Collect builds sparse columns; forward accumulates dose without retaining the full
matrix. Chunk buffers are bounded, but dense per-job dose/variance arrays and a
per-grid duplicate-detection mask still scale with grid size. Collection additionally
needs memory for the accumulated sparse matrices.

`TOPAS_THREADS_PER_JOB` controls particle transport, not collection. Parsing speed,
shared-storage throughput, grid size, and sparse MATLAB export can all affect total
runtime; faster CSV parsing does not eliminate those other costs.

## Averaging repeated transport batches

The same `collect` and `forward` commands handle initially prepared and later-added
batches. The current `NUMBER_OF_BATCHES` setting is irrelevant to collection.
A setup averages all **fully completed** saved batches, using one fixed set for all
columns. Missing, empty, header-only, truncated-grid, and unterminated CSV outputs
are skipped for unmarked jobs. Invalid complete rows, duplicate bins, wrong histories,
unknown warnings and scorer/grid mismatches still fail validation. Files changing
during validation are excluded. No completed batch means existing derived outputs
remain untouched. Rerun collection after more batches finish to refresh the average.

New Slurm workers atomically write `job_status/batch_NNN/<job>.status` as `running`,
`succeeded`, or `failed`. Retries replace stale success before starting TOPAS.
Running/failed jobs are skipped; a succeeded job with invalid or missing output is
an error. Previously submitted workers and direct TOPAS runs need no marker: valid
outputs are recorded as **CSV-complete (exit status unverified)**. Do not remove
status files while workers are running. An abruptly killed worker may leave
`running`; retrying through the worker replaces that state.

Both workflows accept `--reader-workers N` for `collect` and `forward`. The
default is one reader. Multiple readers use separate processes on a single
machine. On Slurm, request enough CPUs for those processes in one allocation.
Each reader needs memory for a dose grid and its CSV parsing buffers. Start
with a small number and measure on your storage before increasing it.

```sh
python water_phantom.py forward --project projects/water-phantom --reader-workers 4
```

Each CSV is read once. A batch contributes to the running average only after
all its jobs validate. The merge follows saved batch order for all worker
counts. In a one-job-per-batch project, a serial run holds the average in
memory and writes no temporary dose arrays. Parallel readers stage at most
one validated score per active reader in these projects. Multi-column
projects also stage the current batch and keep their running column averages
on disk to bound memory use. Allow about 8 bytes per voxel for each staged
dose array and another 8 bytes when full statistics supply a variance array.
Set `TMPDIR` to fast scratch if needed. Temporary files are removed after
reconstruction or failure. Included and skipped batches and their completion
evidence appear in metadata and `indexing.md`.

Every repeated batch has the same history count. Normalized dose is averaged,
not summed; matrix column count and exposure-weight units remain unchanged. Forward
uses the averaged columns and does not require `collect`. It streams corresponding
batch jobs without retaining the full matrix. Individual batches can also be read:

```sh
python patient_workflow.py collect --project projects/my-patient/shift_000/batches/batch_001
python patient_workflow.py forward --project projects/my-patient/shift_000/batches/batch_001
```

Their outputs go into that batch's `derived/`. Its planning snapshot remains at the
setup root. Merged outputs stay in the setup's `derived/`. `batch_metadata_json` in
`result.mat`, stage metadata, and `indexing.md` identify included/excluded batches,
seeds, history counts, output paths and the averaging convention. Decode in MATLAB
with `jsondecode(result.batch_metadata_json)`.

For B > 1 batches, each column's `variance_of_mean.npz` contains
`sum((D_b - mean(D))^2) / (B*(B-1))`. This estimates transport uncertainty conditional
on the **fixed saved source sample**. It does not estimate or reduce finite source-
sampling uncertainty, for phase-space or point-source replay. Single-batch full-statistics outputs
retain their legacy scorer-variance convention. Multi-batch forward standard error
is omitted because combined covariance is not implemented. Exposure weights are not
multiplied by the number of repeated simulations.


## Guarded replay and original-history normalization

New projects distinguish the transported nonempty-history count **N** from the
requested original-history count **H**. CSV history validation uses N. Collected
dose is `Sum/H`, not the TOPAS `Mean = Sum/N`. Empty histories contribute zero dose
but remain in H. Particle weights are preserved; neither particle count nor the sum
of particle weights is the normalization denominator.

For a voxel, let S be the scored sum and s_N the TOPAS sample standard deviation.
The single-batch variance of the original-history mean is reconstructed as:

```text
[(N - 1) * s_N^2 + S^2 * (H - N) / (N * H)] / [H * (H - 1)]
```

This includes the H−N omitted zero histories. N=1 is supported with zero transported
sample variance; H must be at least two. Repeated-batch variance remains conditional
on the fixed replay sample and does not estimate upstream phase-space uncertainty.
Cross-column covariance is still unavailable. MATLAB `replay_metadata_json`, stage
metadata, and indexing reports record the replay policy and both history counts.

Known-affected legacy replay is blocked during collection, forward reconstruction,
batch addition and submission. No scalar correction is applied to old dose: repeated
or misgrouped particles cannot reliably be repaired that way. Prepare and simulate a
fresh project. Legacy projects without the detected trigger remain **unverified**,
not certified correct; their saved normalization convention is retained.

Audit existing projects without opening original source files:

```sh
python tools/audit_replay.py projects --output-dir outputs/replay-audit
```

The audit writes JSON/CSV summaries and checks replay headers, byte sizes, terminal
records and configuration. It is not a complete particle-file integrity scan. Projects
containing only derived dose cannot be assessed. Copied batches without their setup's
`batches.json` are reported but are not automatically added to the collection inventory.
