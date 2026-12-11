"""Assemble native Dij or streaming forward dose from validated TOPAS scores."""
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from functools import partial
from itertools import islice
from multiprocessing import get_context
from pathlib import Path
import time
import tempfile
import shutil
import numpy as np
import scipy.sparse as sp
import SimpleITK as sitk
from pyRadPlan.core import Grid
from pyRadPlan.dij import Dij
from . import manifest as bundle_io
from .scoring import score_chunks, IncompleteScoreError
from .contracts import ResultsPendingError

def _image(vector, grid):
    image = sitk.GetImageFromArray(np.asarray(vector).reshape(grid.dimensions[::-1]))
    image.SetOrigin(tuple(grid.origin))
    image.SetSpacing(tuple(grid.resolution_vector))
    image.SetDirection(tuple(grid.direction_vector))
    return image


def collection_context(path, *, manifest=None, diagnostics=None, reader_workers=1,
                       include_batch_variance=True):
    """Validate completed batches and reduce their columns in inventory order."""
    if type(reader_workers) is not int or reader_workers < 1:
        raise ValueError('reader_workers must be a positive integer')
    from ..batches import locate, inventory
    output_root = Path(path).resolve()
    root, selected = locate(output_root)
    if manifest is not None and '_transport_batches' in manifest:
        return root, output_root, manifest
    manifest = dict(bundle_io.load_manifest(root) if manifest is None else manifest)
    from projects.replay_audit import audit_setup
    replay_audit = audit_setup(root,manifest)
    if any(r['status']=='legacy_unverified' for r in replay_audit):
        print('Legacy replay: known terminal trigger absent; end-of-file replay remains unverified.')
    batches = inventory(root, manifest)
    if selected is not None:
        batches = [b for b in batches if b['batch_id'] == selected]
        if not batches: raise ValueError('Batch is not in the saved index')
    included, excluded, evidence = [], [], []
    columns = len(manifest['jobs'])
    workers = min(reader_workers, sum(len(batch['jobs']) for batch in batches))
    cache = tempfile.TemporaryDirectory(prefix='minibeam-completed-')
    scratch = Path(cache.name)
    average = _ScoreAverage(scratch / 'average', columns, include_batch_variance)
    stage_files = workers > 1 or columns > 1
    tasks = ((batch['batch_id'], job, column, columns,
              scratch / batch['batch_id'] if stage_files else None)
             for batch in batches for column, job in enumerate(batch['jobs']))
    read_job = partial(_validate_job, root=root, grid=manifest['dose_grid'],
                       normalization=manifest['normalization'], qualify_job_id=len(batches) > 1)
    print(f'Reading TOPAS scores with {workers} CSV reader worker{"s" if workers != 1 else ""}.', flush=True)
    if stage_files:
        print(f'Score scratch directory: {scratch}', flush=True)
    try:
        with closing(_ordered_scores(read_job, tasks, workers)) as scores:
            for batch in batches:
                batch_id = batch['batch_id']
                checked_jobs, pending, warnings = [], [], []
                # Consume every job, even if another job in this batch was incomplete.
                for job in batch['jobs']:
                    check, reason, job_warnings, arrays = next(scores)
                    if reason:
                        pending.append(dict(job_id=job['job_id'], reason=reason))
                    else:
                        checked_jobs.append(check)
                        warnings.extend(job_warnings)
                directory = scratch / batch_id
                if pending:
                    excluded.append(dict(batch_id=batch_id, jobs=pending,
                        missing_jobs=[j['job_id'] for j in pending if j['reason']=='missing CSV']))
                    print(f"Excluded {batch_id}: "+'; '.join(j['job_id']+': '+j['reason'] for j in pending))
                else:
                    average.add(directory, arrays, len(included) + 1)
                    included.append(batch)
                    evidence.append(dict(batch_id=batch_id, jobs=checked_jobs))
                    if diagnostics is not None:
                        diagnostics.extend(warnings)
                if directory.exists():
                    shutil.rmtree(directory)
                del arrays
        if not included:
            raise ResultsPendingError('No fully completed transport batches; existing derived outputs are unchanged')
    except BaseException:
        cache.cleanup()
        raise
    manifest['_score_cache'] = cache
    manifest['_score_average'] = average
    manifest['_transport_batches'] = included
    repeated = len(included) > 1
    variance_available = repeated or all(job['scorer_variance_available'] for job in evidence[0]['jobs'])
    metadata = dict(reader_workers=workers, variance_available=variance_available,
        included_batches=[b['batch_id'] for b in included], excluded_batches=excluded,
        replay_audit=replay_audit, completion_evidence=evidence, number_averaged=len(included), method='arithmetic mean of equal-history normalized columns',
        source_reuse='fixed saved replay particles; no reduction of source-sampling uncertainty',
        variance_convention=('between-batch variance / number of batches; conditional transport uncertainty'
                             if repeated else ('original-history variance with analytic zero histories' if any(j.get('replay_policy') for j in manifest['jobs']) else 'legacy single-batch scorer variance')),
        fingerprints=[dict(batch_id=b['batch_id'], fingerprint=b.get('batch_fingerprint',manifest['bundle_id'])) for b in included],
        jobs=[dict(batch_id=b['batch_id'], job_id=j['job_id'], seed=j['seed'],
                   histories=j['histories'], normalization_histories=j.get('normalization_histories',j['histories']), replay_policy=j.get('replay_policy'), output=j['output']) for b in included for j in b['jobs']])
    if not variance_available:
        metadata['variance_convention'] = 'unavailable: single batch without scorer standard deviation'
        manifest['forward_uncertainty'] = metadata['variance_convention']
    manifest['batch_metadata'] = metadata
    if repeated:
        manifest['forward_uncertainty'] = 'unavailable: batch averaging; combined covariance not implemented'
    print('Averaging completed batches: '+', '.join(metadata['included_batches']))
    return root, output_root, manifest


def _ordered_scores(read_job, tasks, workers):
    """Bound parallel submissions and yield in the same order as serial reads."""
    if workers == 1:
        yield from map(read_job, tasks)
        return
    tasks = iter(tasks)
    pool = ProcessPoolExecutor(max_workers=workers, mp_context=get_context('spawn'))
    try:
        pending = deque(pool.submit(read_job, task) for task in islice(tasks, workers))
        for task in tasks:
            # Submit the replacement only after the consumer has used this result.
            yield pending.popleft().result()
            pending.append(pool.submit(read_job, task))
        while pending:
            yield pending.popleft().result()
    finally:
        pool.shutdown(cancel_futures=True)


def _validate_job(task, *, root, grid, normalization, qualify_job_id):
    batch_id, job, column, columns, directory = task
    output = bundle_io.bundle_path(root, job['output'])
    status_path = root/'job_status'/batch_id/(job['job_id']+'.status')
    status = status_path.read_text().strip() if status_path.exists() else None
    if status not in (None, 'running', 'failed', 'succeeded'):
        raise ValueError(f'Invalid worker status: {status_path}')
    if status in ('running', 'failed'):
        return None, 'worker '+status, (), None
    before = _file_identity(output)
    if before is None or not output.is_file():
        if status == 'succeeded':
            raise ValueError(f'Successful job has no CSV: {output}')
        return None, 'missing CSV', (), None
    checked = (dict(job, job_id=batch_id+'/'+job['job_id'])
               if qualify_job_id or batch_id != 'batch_000' else job)
    warnings = []
    try:
        dose, variance = _read_score(root, checked, grid, normalization, warnings,
                                     column+1, columns, time.monotonic())
    except (ValueError, OSError) as error:
        if _file_identity(output) != before:
            return None, 'CSV changed during validation', (), None
        if isinstance(error, IncompleteScoreError) and status != 'succeeded':
            return None, str(error), (), None
        raise
    after_status = status_path.read_text().strip() if status_path.exists() else None
    if _file_identity(output) != before or after_status != status:
        return None, 'CSV or worker status changed during validation', (), None
    evidence = dict(job_id=job['job_id'], scorer_variance_available=variance is not None,
                    evidence='worker-succeeded and CSV-complete' if status else 'CSV-complete (exit status unverified)')
    if directory is None:
        return evidence, None, warnings, (dose, variance)
    # Transfer metadata only between processes. Large arrays stay on scratch.
    directory.mkdir(exist_ok=True)
    np.save(directory/f'{column}-dose.npy', dose)
    if variance is not None:
        np.save(directory/f'{column}-variance.npy', variance)
    return evidence, None, warnings, None


class _ScoreAverage:
    """Reduce normalized columns without retaining earlier batch arrays."""

    def __init__(self, directory, columns, include_batch_variance):
        self.directory = directory
        self.columns = columns
        self.include_batch_variance = include_batch_variance
        self.single = None

    @staticmethod
    def _update(mean, dose, m2, count):
        if m2 is None:
            # The incoming batch array can be reused once its job has validated.
            dose -= mean
            dose /= count
            mean += dose
            return
        delta = dose - mean
        mean += delta / count
        delta *= dose - mean
        m2 += delta

    def add(self, batch_dir, arrays, count):
        if self.columns == 1:
            if arrays is None:
                variance = batch_dir/'0-variance.npy'
                arrays = (np.load(batch_dir/'0-dose.npy'),
                          np.load(variance) if count == 1 and variance.exists() else None)
            dose, variance = arrays
            if count == 1:
                self.single = dose, variance, None
            else:
                mean, _, m2 = self.single
                if count == 2 and self.include_batch_variance:
                    m2 = np.zeros_like(mean)
                self._update(mean, dose, m2, count)
                self.single = mean, None, m2
            return

        # Multi-column runs retain one running mean per column on disk, so
        # forward reconstruction can still handle large influence matrices.
        self.directory.mkdir(exist_ok=True)
        for column in range(self.columns):
            mean_path = self.directory/f'{column}-dose.npy'
            variance_path = self.directory/f'{column}-variance.npy'
            dose_path = batch_dir/f'{column}-dose.npy'
            if count == 1:
                dose_path.replace(mean_path)
                source_variance = batch_dir/f'{column}-variance.npy'
                if source_variance.exists():
                    source_variance.replace(variance_path)
                continue
            mean = np.load(mean_path, mmap_mode='r+')
            m2 = None
            if count == 2:
                variance_path.unlink(missing_ok=True)
            if self.include_batch_variance:
                if count == 2:
                    m2 = np.lib.format.open_memmap(variance_path, mode='w+', dtype=mean.dtype,
                                                   shape=mean.shape)
                    m2.fill(0)
                else:
                    m2 = np.load(variance_path, mmap_mode='r+')
            self._update(mean, np.load(dose_path), m2, count)
            del mean, m2

    def score(self, column, count, variance_available):
        if self.columns == 1:
            mean, variance, m2 = self.single
        else:
            mean = np.load(self.directory/f'{column}-dose.npy')
            variance = m2 = None
            if variance_available and (count == 1 or self.include_batch_variance):
                moment = np.load(self.directory/f'{column}-variance.npy')
                if count == 1:
                    variance = moment
                else:
                    m2 = moment
        if count > 1 and m2 is not None:
            variance = m2 / (count * (count - 1))
        return mean, variance if variance_available else None


def _file_identity(path):
    try:
        stat = path.stat()
        return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns
    except FileNotFoundError:
        return None


def _read_score(root, job, grid, normalization, diagnostics, number, total, started_all):
    output = bundle_io.bundle_path(root, job['output'])
    nvox = int(np.prod(grid['dimensions']))
    started = last_update = time.monotonic()
    print(f"Reading {number}/{total}: {job['job_id']} — {output} "
          f"({output.stat().st_size / 1024**2:.1f} MiB)", flush=True)
    dose, variance = np.empty(nvox), None
    processed = 0
    for row, value, var in score_chunks(output, job, grid, diagnostics=diagnostics, normalization=normalization, detect_incomplete=True):
        dose[row] = value
        if var is not None:
            if variance is None:
                variance = np.empty(nvox)
            variance[row] = var
        processed += len(row)
        now = time.monotonic()
        if now-last_update >= 5:
            print(f"  {job['job_id']}: {processed:,}/{nvox:,} bins ({processed/nvox:.0%}); {now-started:.1f} s", flush=True)
            last_update = now
    print(f"Validated {number}/{total}: {job['job_id']} in {time.monotonic()-started:.1f} s; "
          f"total elapsed {time.monotonic()-started_all:.1f} s", flush=True)
    return dose, variance


def iter_scores(bundle_dir, *, manifest=None, diagnostics=None, reader_workers=1):
    _, _, manifest = collection_context(bundle_dir, manifest=manifest, diagnostics=diagnostics,
                                        reader_workers=reader_workers)
    count = len(manifest['_transport_batches'])
    try:
        for column, job in enumerate(manifest['jobs']):
            dose, variance = manifest['_score_average'].score(
                column, count, manifest['batch_metadata']['variance_available'])
            yield job, dose, variance
    finally:
        manifest['_score_cache'].cleanup()


def collect_results(bundle_dir, max_matrix_bytes, *, manifest=None, diagnostics=None, reader_workers=1) -> Dij:
    root, output_root, manifest = collection_context(bundle_dir, manifest=manifest, diagnostics=diagnostics,
                                                     reader_workers=reader_workers)
    try:
        columns, variances = [], []
        total_bytes = 0
        for _, dose, variance in iter_scores(root, manifest=manifest, diagnostics=diagnostics):
            column = sp.csc_matrix(dose[:, None])
            total_bytes += column.data.nbytes + column.indices.nbytes + column.indptr.nbytes
            if variance is not None:
                var_column = sp.csc_matrix(variance[:, None])
                variances.append(var_column)
                total_bytes += var_column.data.nbytes + var_column.indices.nbytes + var_column.indptr.nbytes
            if 2 * total_bytes > max_matrix_bytes:
                raise MemoryError("Matrix assembly exceeds max_matrix_bytes; use streaming forward dose or a coarser grid")
            columns.append(column)
        matrix = sp.hstack(columns, format="csc")
        derived = output_root / "derived"
        derived.mkdir(exist_ok=True)
        from ..workflow.collection import atomic_path
        variance_path = derived / "variance_of_mean.npz"
        if variances:
            with atomic_path(variance_path) as temp:
                sp.save_npz(temp, sp.hstack(variances, format="csc"))
        else:
            variance_path.unlink(missing_ok=True)
        # Keep uncertainty separate: upstream Dij's variance multiplication uses
        # w rather than w^2. Our forward path below propagates independent errors.
        jobs = manifest["jobs"]
        return Dij(dose_grid=Grid.model_validate(manifest["dose_grid"]),
                   ct_grid=Grid.model_validate(manifest["ct_grid"]), physical_dose=matrix,
                   num_of_beams=len({j["beam_index"] for j in jobs}),
                   beam_num=np.array([j["beam_index"] - 1 for j in jobs]),
                   ray_num=np.array([j["ray_index"] - 1 for j in jobs]),
                   bixel_num=np.array([j["beamlet_index"] - 1 for j in jobs]))
    finally:
        manifest['_score_cache'].cleanup()


def collect_forward(weights, bundle_dir, *, manifest=None, diagnostics=None, on_beam=None, reader_workers=1):
    # Reject invalid weights before inspecting simulation completion.
    from ..batches import locate
    base, _ = locate(bundle_dir)
    manifest = bundle_io.load_manifest(base) if manifest is None else manifest
    weights = np.asarray(weights, dtype=float)
    if weights.shape != (len(manifest["jobs"]),) or not np.isfinite(weights).all() or np.any(weights < 0):
        raise ValueError(f"Weights must be one finite nonnegative exposure per saved dose column in {manifest.get('weight_units','primary photons')}")
    root, _, manifest = collection_context(bundle_dir, manifest=manifest, diagnostics=diagnostics,
                                           reader_workers=reader_workers, include_batch_variance=False)
    try:
        grid = Grid.model_validate(manifest["dose_grid"])
        dose_sum = np.zeros(grid.num_voxels)
        export_error = (manifest['batch_metadata']['variance_available']
                        and manifest.get('normalization') != 'original_accelerator_history'
                        and len(manifest['_transport_batches']) == 1)
        variance_sum = np.zeros(grid.num_voxels) if export_error else None
        current_beam = None
        beam_sum = np.zeros(grid.num_voxels) if on_beam is not None else None
        for w, (job, dose, variance) in zip(weights, iter_scores(root, manifest=manifest, diagnostics=diagnostics)):
            if on_beam is not None:
                if current_beam is not None and current_beam != job['beam_index']:
                    on_beam(current_beam, _image(beam_sum, grid))
                    beam_sum.fill(0.)
                current_beam = job['beam_index']
                beam_sum += w * dose
            dose_sum += w * dose
            if export_error:
                variance_sum += w * w * variance
        if on_beam is not None and current_beam is not None:
            on_beam(current_beam, _image(beam_sum, grid))
        result = {"physical_dose": _image(dose_sum, grid)}
        if export_error:
            result['physical_dose_std_error'] = _image(np.sqrt(variance_sum), grid)
        return result
    finally:
        manifest['_score_cache'].cleanup()
