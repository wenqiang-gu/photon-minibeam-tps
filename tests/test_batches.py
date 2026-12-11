"""Batch invariants: fixed replay, saved-only append, averaging, portable submission."""
import ast
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest
import scipy.sparse as sp
import SimpleITK as sitk
from scipy.io import loadmat
from projects import add_batches as batches
from minibeam.topas import results
from minibeam.topas.manifest import load_manifest
from minibeam.workflow.artifacts import save_planning_snapshot
from minibeam.workflow.collection import collect_bundle
from test_results import fake_results


def prepared(case):
    ct, plan, cst, stf, engine = case
    root = engine.prepare_jobs(ct, cst, stf)
    save_planning_snapshot(ct,cst,plan,stf,root,{})
    fake_results(root)
    return root


def batch_results(root, record, factor):
    manifest = load_manifest(root)
    for original, job in zip(manifest['jobs'],record['jobs']):
        lines = (root/original['output']).read_text().replace(original['scorer'],job['scorer']).splitlines()
        for i,line in enumerate(lines):
            if line.startswith('#'): continue
            row = line.split(',')
            for k in (3,4,6): row[k] = str(float(row[k])*factor)
            lines[i] = ','.join(row)
        (root/job['output']).write_text('\n'.join(lines)+'\n')


def test_append_and_average(case, tmp_path):
    root = prepared(case)
    before = {str(p.relative_to(root)): batches.sha256(p) for p in root.rglob('*') if p.is_file()}
    batches.add(root, 2, dry_run=True)
    assert not (root/'batches.json').exists()
    batches.add(root, 2)
    for name,h in before.items(): assert batches.sha256(root/name)==h
    manifest=load_manifest(root)
    records=batches.inventory(root,manifest)
    assert len(records)==3
    seeds=[j['seed'] for b in records for j in b['jobs']]
    assert len(set(seeds))==len(seeds)
    for b,factor in zip(records[1:],[3,5]): batch_results(root,b,factor)
    baseline=results.collect_results(root/'batches/batch_001', 10**8).physical_dose.flat[0].toarray()/3
    merged=results.collect_results(root,10**8).physical_dose.flat[0].toarray()
    np.testing.assert_allclose(merged,baseline*3)
    variance=sp.load_npz(root/'derived/variance_of_mean.npz').toarray()
    np.testing.assert_allclose(variance,baseline**2*4/3)
    forward=results.collect_forward([2,7],root)
    np.testing.assert_allclose(sitk.GetArrayFromImage(forward['physical_dose']).ravel(),merged@[2,7])
    assert 'physical_dose_std_error' not in forward
    collect_bundle(root,'collect')
    saved=loadmat(root/'derived/result.mat',simplify_cells=True)
    assert saved['dij']['physicalDose'].shape[1]==2
    assert json.loads(saved['batch_metadata_json'])['number_averaged']==3
    assert 'fixed saved replay' in (root/'derived/indexing.md').read_text()
    # Original inputs not needed, paths remain portable.
    moved=tmp_path/'relocated';shutil.move(root,moved)
    batches.add(moved,1)
    collect_bundle(moved/'batches/batch_001','collect')
    assert (moved/'batches/batch_001/derived/result.mat').exists()
    np.testing.assert_allclose(results.collect_results(moved,10**8).physical_dose.flat[0].toarray(), merged)


def test_missing_and_malformed_partial(case):
    root=prepared(case);batches.add(root,2)
    records=batches.inventory(root,load_manifest(root))
    batch_results(root,records[1],2)
    batch_results(root,records[2],4)
    (root/records[2]['jobs'][1]['output']).unlink()
    _,_,m=results.collection_context(root)
    assert m['batch_metadata']['included_batches']==['batch_000','batch_001']
    assert m['batch_metadata']['excluded_batches'][0]['batch_id']=='batch_002'
    (root/records[2]['jobs'][0]['output']).write_text('broken\n')
    with pytest.raises(ValueError): results.collect_results(root,10**8)


def test_seed_determinism_lock_integrity(case,tmp_path):
    root=prepared(case);other=tmp_path/'copy';shutil.copytree(root,other)
    batches.add(root,1);batches.add(root,2);batches.add(other,3)
    assert (root/'batches.json').read_bytes()==(other/'batches.json').read_bytes()
    (root/'.batch-add.lock').touch()
    with pytest.raises(ValueError,match='locked'):batches.add(root,1)
    (root/'.batch-add.lock').unlink()
    (root/'batches/batch_001/jobs/bixel_000001.txt').write_text('corrupt')
    with pytest.raises(ValueError,match='parameters differ'):batches.add(root,1)


@pytest.mark.parametrize('count',[0,-1,True,1.2])
def test_count_validation(case,count):
    root=prepared(case)
    with pytest.raises(ValueError,match='positive integer'): batches.add(root,count)


def test_initial_engine_and_native(case):
    ct,plan,cst,stf,engine=case
    engine.number_of_batches=3
    root=engine.prepare_jobs(ct,cst,stf)
    assert len(batches.inventory(root,load_manifest(root)))==3
    fake_results(root)
    for b in batches.inventory(root,load_manifest(root))[1:]:batch_results(root,b,2)
    dij=engine._calc_dose(ct,cst,stf)
    assert dij.physical_dose.flat[0].shape[1]==2


def test_cli_study_dry_run_and_slurm(case,tmp_path):
    root=prepared(case); study=tmp_path/'study';study.mkdir()
    shutil.move(root,study/'shift_000');root=study/'shift_000'
    (study/'study.json').write_text(json.dumps({'setups':[{'directory':'shift_000'}]}))
    script=Path(__file__).parents[1]/'projects/add_batches.py'
    p=subprocess.run([sys.executable,str(script),str(study),'--count','2','--dry-run'],capture_output=True,text=True)
    assert p.returncode==0,p.stderr
    assert not (root/'batches.json').exists()
    batches.main([str(study),'--count','2'])
    from projects.submit_topas import discover
    tasks=discover(study)
    assert len(tasks)==6 and len({(t['batch_id'],t['job_id']) for t in tasks})==6
    one=discover(root/'batches/batch_002')
    assert len(one)==2
    assert all(t['bundle']==str(root) for t in one)
    selected = [root/'batches/batch_002', root/'batches/batch_000']
    tasks = discover(selected[0], additional_batches=selected[1:])
    assert [t['batch_id'] for t in tasks] == ['batch_002'] * 2 + ['batch_000'] * 2
    with pytest.raises(ValueError, match='Duplicate batch'):
        discover(selected[0], additional_batches=selected)
    ast.parse(script.read_text(),feature_version=(3,8))


def test_saved_forward_batch_plot(case):
    root=prepared(case);batches.add(root,1)
    batch_results(root,batches.inventory(root,load_manifest(root))[1],2)
    collect_bundle(root,'forward',weight_per_bixel=2)
    metadata=json.loads((root/'derived/forward_metadata.json').read_text())
    assert metadata['batch_metadata']['number_averaged']==2
    assert metadata['dose_plot']['status']=='complete'
    assert metadata['dose_plot']['beams'][0]['batch_metadata']['number_averaged']==2

@pytest.mark.parametrize('source', ['point','phase_space'])
@pytest.mark.parametrize('execution', ['separate','combined'])
def test_modes_and_saved_source_removal(case,tmp_path,source,execution):
    from minibeam import TOPASPhotonEngine
    from test_phase_space import make_iaea
    ct,plan,cst,stf,_=case
    base=make_iaea(tmp_path/'source')
    config={'type':'point'} if source=='point' else {'type':'phase_space','file_base':str(base)}
    engine=TOPASPhotonEngine(plan, water=True, source_config=config, beamlet_execution=execution, number_of_batches=2)
    root=engine.prepare_jobs(ct,cst,stf)
    for suffix in ('.phsp','.header'):Path(str(base)+suffix).unlink()
    fake_results(root)
    record=batches.inventory(root,load_manifest(root))[1]
    batch_results(root,record,3)
    batches.add(root,1)
    m=engine.collect_results(root).physical_dose.flat[0]
    np.testing.assert_allclose(m.toarray()[0],[2e-10,4e-10])
    assert m.shape[1]==2
    jobs=load_manifest(root)['jobs']
    for job in jobs:
        assert 'PhaseSpaceMultipleUse = 1' in (root/job['parameter_file']).read_text()


@pytest.mark.parametrize('module_name', ['patient_workflow','water_phantom'])
def test_workflow_settings(module_name,monkeypatch,tmp_path):
    import importlib
    module=importlib.import_module(module_name)
    monkeypatch.setattr(module,'NUMBER_OF_BATCHES',4)
    monkeypatch.setattr(module,'RANDOM_SEED',9876)
    settings=module.planning_settings()
    assert settings.number_of_batches==4 and settings.random_seed==9876
    from minibeam.workflow.planning import topas_settings
    for bad in (True,0,-1,1.5):
        with pytest.raises(ValueError):
            topas_settings(project_dir=tmp_path,source_type='point',phase_space_file_bases=[],
                histories=10,num_threads=1,execution='combined',water=True,enable_opengl=False,
                dose_spacing_mm=None,number_of_batches=bad)


@pytest.mark.topas
@pytest.mark.parametrize('source',['point','phase_space'])
def test_local_repeated_replay(case,tmp_path,source):
    import os
    from minibeam import TOPASPhotonEngine
    from test_phase_space import make_iaea
    exe=os.environ.get('PHOTON_TPS_TOPAS')
    if not exe:pytest.skip('Set PHOTON_TPS_TOPAS')
    ct,plan,cst,stf,_=case
    base=make_iaea(tmp_path/'source',original=100,records=[(1,-1.,0.,0.,0.,0.,1.,1,0)])
    config={'type':'point'} if source=='point' else {'type':'phase_space','file_base':str(base)}
    engine=TOPASPhotonEngine(plan,water=True,histories=100,source_config=config,number_of_batches=2)
    root=engine.prepare_jobs(ct,cst,stf)
    records=batches.inventory(root,load_manifest(root))
    for record in records:
        for job in record['jobs']:
            p=subprocess.run([exe,job['parameter_file']],cwd=root,capture_output=True,text=True)
            assert p.returncode==0,p.stdout+p.stderr
    matrix=engine.collect_results(root).physical_dose.flat[0]
    assert matrix.shape[1]==2
    dose=engine.collect_forward([1,1],root)['physical_dose']
    np.testing.assert_allclose(matrix@[1,1],sitk.GetArrayFromImage(dose).ravel())


def test_batch_warnings_and_original_batch_selection(case,capsys):
    from test_scorer_warnings import inject
    root=prepared(case);batches.add(root,1)
    records=batches.inventory(root,load_manifest(root))
    batch_results(root,records[1],2)
    inject(root/records[1]['jobs'][0]['output'])
    capsys.readouterr()
    collect_bundle(root,'forward')
    output=capsys.readouterr().out
    assert output.count('Scorer warning for ')==1
    m=json.loads((root/'derived/forward_metadata.json').read_text())
    assert m['review_required']
    assert m['scorer_warnings'][0]['job_id'].startswith('batch_001/')
    assert len(m['dose_plot']['beams'][0]['scorer_warnings'])==1
    # Batch zero is addressable without collecting the other batch.
    collect_bundle(root/'batches/batch_000','collect')
    m=json.loads((root/'batches/batch_000/derived/collect_metadata.json').read_text())
    assert m['batch_metadata']['included_batches']==['batch_000']


def test_rollback_on_index_publication_failure(case,monkeypatch):
    root=prepared(case)
    original=batches.atomic_json
    def fail(path,value):
        if Path(path).name=='batches.json':raise OSError('synthetic publication failure')
        return original(path,value)
    monkeypatch.setattr(batches,'atomic_json',fail)
    with pytest.raises(OSError,match='publication'):batches.add(root,2)
    assert not (root/'batches.json').exists()
    assert not (root/'.batch-add.lock').exists()
    assert not list((root/'batches').iterdir())


def test_default_shell_and_override(case,tmp_path):
    root=prepared(case)
    shell=Path(__file__).parents[1]/'projects/add_batches.sh'
    for arguments,expected in [([], '1 existing + 3 additional = 4'),(['--count','2'],'1 existing + 2 additional = 3')]:
        result=subprocess.run(['bash',str(shell),str(root),'--dry-run',*arguments],capture_output=True,text=True)
        assert result.returncode==0,result.stderr
        assert expected in result.stdout
    assert not (root/'batches.json').exists()

@pytest.mark.parametrize('unfinished', ['empty', 'header', 'bins', 'tail', 'running', 'failed'])
def test_skip_unfinished_and_keep_mean(case, unfinished):
    root = prepared(case)
    baseline = results.collect_results(root, 10**8).physical_dose.flat[0].toarray()
    batches.add(root, 1)
    record = batches.inventory(root, load_manifest(root))[1]
    batch_results(root, record, 5)
    job = record['jobs'][0]
    path = root/job['output']
    lines = path.read_text().splitlines(keepends=True)
    if unfinished == 'empty': path.write_text('')
    elif unfinished == 'header': path.write_text(lines[0])
    elif unfinished == 'bins': path.write_text(''.join(lines[:-1]))
    elif unfinished == 'tail': path.write_text(''.join(lines[:-1])+lines[-1][:3])
    else:
        status = root/'job_status'/'batch_001'/(job['job_id']+'.status')
        status.parent.mkdir(parents=True);status.write_text(unfinished+'\n')
    np.testing.assert_allclose(results.collect_results(root,10**8).physical_dose.flat[0].toarray(),baseline)
    forward = results.collect_forward([1,1],root)
    np.testing.assert_allclose(sitk.GetArrayFromImage(forward['physical_dose']).ravel(),baseline.sum(axis=1))
    _,_,m = results.collection_context(root)
    assert m['batch_metadata']['number_averaged']==1
    assert m['batch_metadata']['excluded_batches'][0]['jobs']
    m['_score_cache'].cleanup()


def test_successful_worker_incomplete_is_error(case):
    root = prepared(case)
    job = load_manifest(root)['jobs'][0]
    (root/job['output']).write_text('')
    status = root/'job_status'/'batch_000'/(job['job_id']+'.status')
    status.parent.mkdir(parents=True);status.write_text('succeeded\n')
    with pytest.raises(ValueError, match='Empty CSV'):
        results.collect_forward([1,1],root)


def test_no_complete_preserves_outputs(case):
    from minibeam.topas.contracts import ResultsPendingError
    root = prepared(case)
    collect_bundle(root,'forward')
    before = {p.name:p.read_bytes() for p in (root/'derived').iterdir() if p.is_file()}
    for job in load_manifest(root)['jobs']:
        (root/job['output']).write_text('')
    with pytest.raises(ResultsPendingError):collect_bundle(root,'forward')
    assert before == {p.name:p.read_bytes() for p in (root/'derived').iterdir() if p.is_file()}


def test_changing_csv_excluded_and_cache_used_once(case, monkeypatch):
    root = prepared(case);batches.add(root,1)
    record = batches.inventory(root,load_manifest(root))[1];batch_results(root,record,3)
    real = results._read_score
    calls=[]
    def read(*args, **kwargs):
        calls.append(args[1]['job_id'])
        result=real(*args, **kwargs)
        if args[1]['job_id'].startswith('batch_001/'):
            with (root/args[1]['output']).open('a') as f:f.write('\n')
        return result
    monkeypatch.setattr(results,'_read_score',read)
    _,_,manifest=results.collection_context(root)
    assert manifest['batch_metadata']['included_batches']==['batch_000']
    count=len(calls)
    list(results.iter_scores(root,manifest=manifest))
    assert len(calls)==count
    assert not Path(manifest['_score_cache'].name).exists()


@pytest.mark.parametrize('one_column', [True, False])
def test_parallel_streaming_matches_serial(case, one_column, monkeypatch):
    if one_column:
        case[3].beams = case[3].beams[:1]
        case[-1].beamlet_execution = 'combined'
    root = prepared(case)
    batches.add(root, 5)
    records = batches.inventory(root, load_manifest(root))
    for record, factor in zip(records[1:], [2, 3, 4, 5, 6]):
        batch_results(root, record, factor)
    (root/records[2]['jobs'][-1]['output']).write_text('')

    serial = list(results.iter_scores(root))
    weights = [2] if one_column else [2, 5]
    expected_forward = sum(weight * score[1] for weight, score in zip(weights, serial))
    staged_counts = []
    real = results._ScoreAverage.add

    def add(average, batch_dir, arrays, count):
        staged_counts.append(len(list(average.directory.parent.glob('batch_*/*-dose.npy'))))
        return real(average, batch_dir, arrays, count)

    monkeypatch.setattr(results._ScoreAverage, 'add', add)
    _, _, manifest = results.collection_context(root, reader_workers=2)
    scratch = Path(manifest['_score_cache'].name)
    assert not list(scratch.glob('batch_*'))
    metadata = manifest['batch_metadata']
    assert metadata['reader_workers'] == 2
    assert metadata['included_batches'] == ['batch_000', 'batch_001', 'batch_003', 'batch_004', 'batch_005']
    assert metadata['excluded_batches'][0]['batch_id'] == 'batch_002'
    assert max(staged_counts) <= len(weights) + 1
    for expected, parallel in zip(serial, results.iter_scores(root, manifest=manifest)):
        np.testing.assert_array_equal(expected[1], parallel[1])
        np.testing.assert_array_equal(expected[2], parallel[2])
    assert not scratch.exists()
    result = results.collect_forward(weights, root, reader_workers=2)
    np.testing.assert_array_equal(sitk.GetArrayFromImage(result['physical_dose']).ravel(), expected_forward)
    assert 'physical_dose_std_error' not in result


def test_serial_single_column_forward_needs_no_array_cache(case, monkeypatch):
    case[3].beams = case[3].beams[:1]
    case[-1].beamlet_execution = 'combined'
    root = prepared(case)
    batches.add(root, 1)
    batch_results(root, batches.inventory(root, load_manifest(root))[1], 3)

    def forbidden(*args, **kwargs):
        pytest.fail('Serial single-column forward wrote a temporary score array')

    monkeypatch.setattr(results.np, 'save', forbidden)
    result = results.collect_forward([1], root)
    assert sitk.GetArrayFromImage(result['physical_dose']).ravel()[0] == pytest.approx(2e-10)


def test_parallel_validation_error_preserves_outputs(case):
    root = prepared(case)
    collect_bundle(root, 'forward')
    derived = root/'derived'
    before = (derived/'dose_scoring_grid.mha').read_bytes()
    batches.add(root, 1)
    record = batches.inventory(root, load_manifest(root))[1]
    batch_results(root, record, 2)
    job = record['jobs'][-1]
    (root/job['output']).write_text('')
    status = root/'job_status'/'batch_001'/(job['job_id']+'.status')
    status.parent.mkdir(parents=True)
    status.write_text('succeeded\n')
    with pytest.raises(ValueError, match='Empty CSV'):
        collect_bundle(root, 'forward', reader_workers=2)
    assert (derived/'dose_scoring_grid.mha').read_bytes() == before


@pytest.mark.parametrize('full', [False, True])
def test_report_choice_and_forward_collection(case, full):
    engine = case[-1]
    if full:
        engine.full_statistics = True
    root = prepared(case)
    batches.add(root, 1)
    manifest = load_manifest(root)
    assert manifest['full_statistics'] is full
    records = batches.inventory(root, manifest)
    report = '4 "Sum" "Mean" "Histories" "Standard_Deviation"' if full else '2 "Sum" "Histories"'
    for record in records:
        for job in record['jobs']:
            assert '/Report = ' + report in (root/job['parameter_file']).read_text()

    derived = root/'derived'
    def saved_dose():
        collect_bundle(root, 'forward')
        return sitk.GetArrayFromImage(sitk.ReadImage(derived/'dose_scoring_grid.mha'))
    reference = saved_dose()
    results.collect_results(root, 10**8)
    assert (derived/'variance_of_mean.npz').exists()
    batch_results(root, records[1], 3)
    if not full:
        for record in records:
            for job in record['jobs']:
                path = root/job['output']
                lines = []
                for line in path.read_text().splitlines():
                    if line.startswith('#'):
                        line = line.replace('Sum Mean Histories_with_Scorer_Active Standard_Deviation',
                                            'Sum Histories_with_Scorer_Active')
                    else:
                        x, y, z, total, _, histories, _ = line.split(',')
                        line = ','.join([x, y, z, total, histories])
                    lines.append(line)
                path.write_text('\n'.join(lines)+'\n')
    # Recollect a single completed batch over the previous full-statistics artifacts.
    marker = root/'job_status/batch_001'/ (records[1]['jobs'][0]['job_id']+'.status')
    marker.parent.mkdir(parents=True)
    marker.write_text('running\n')
    np.testing.assert_array_equal(saved_dose(), reference)
    assert (derived/'dose_std_error_dose_grid.mha').exists() is full
    baseline = results.collect_results(root, 10**8).physical_dose.flat[0].toarray()
    assert (derived/'variance_of_mean.npz').exists() is full
    metadata = json.loads((derived/'forward_metadata.json').read_text())
    assert metadata['batch_metadata']['variance_available'] is full
    marker.unlink()
    np.testing.assert_allclose(saved_dose(), 2*reference, atol=0)
    results.collect_results(root, 10**8)
    np.testing.assert_allclose(sp.load_npz(derived/'variance_of_mean.npz').toarray(), baseline**2, atol=0)
