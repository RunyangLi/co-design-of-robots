"""Preserving adapter around official LOKI body generation and orientation reads.

No generator, mutation, seed, texture, or similarity-rule implementation is
replaced here. The caller owns incremental acceptance, SQLite, resource limits,
process lifetime, and ordering. Raw outputs are never deleted by this module.
Python 3.8 compatible; call setup_worker as a multiprocessing initializer.
"""
from __future__ import annotations

import hashlib
import importlib
import inspect
import json
import os
from pathlib import Path
import pickle
import re
import sys
import time
import traceback

REPOSITORY = Path(__file__).resolve().parents[1]
DERL_ROOT = REPOSITORY / 'derl'
RAW_ROOT = None
OFFICIAL_GENERATOR = None
OFFICIAL_ORIENTATIONS = None
SOURCE_INFO = {}


def _sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def _atomic_json(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp.' + str(os.getpid()))
    with tmp.open('w') as handle:
        json.dump(value, handle, ensure_ascii=False, sort_keys=True)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(str(tmp), str(path))


def _load_official():
    global OFFICIAL_GENERATOR, OFFICIAL_ORIENTATIONS, SOURCE_INFO
    # Both upstream tools/ directories are namespace packages. derl/tools has
    # evolution.py; repository/tools has parameter-conversion helpers.
    for location in [REPOSITORY, DERL_ROOT]:
        value = str(location)
        if value in sys.path:
            sys.path.remove(value)
        sys.path.insert(0, value)
    evolution = importlib.import_module('tools.evolution')
    similarity = importlib.import_module('derl.utils.similarity')
    expected = DERL_ROOT / 'tools/evolution.py'
    if Path(evolution.__file__).resolve() != expected.resolve():
        raise RuntimeError('tools.evolution resolved to an unexpected source: ' + str(evolution.__file__))
    if Path(inspect.getsourcefile(evolution.limb_count_pop_init)).resolve() != expected.resolve():
        raise RuntimeError('The generation callable is not the official source function')
    expected_similarity = DERL_ROOT / 'derl/utils/similarity.py'
    if Path(similarity.__file__).resolve() != expected_similarity.resolve():
        raise RuntimeError('Orientation reader resolved to unexpected source')
    OFFICIAL_GENERATOR = evolution.limb_count_pop_init
    OFFICIAL_ORIENTATIONS = similarity.geom_orientations_from_xml
    SOURCE_INFO = {
        'generator': str(expected),
        'generator_sha256': _sha_bytes(expected.read_bytes()),
        'orientation_reader': str(expected_similarity),
        'orientation_reader_sha256': _sha_bytes(expected_similarity.read_bytes()),
        'generation_function': 'tools.evolution.limb_count_pop_init',
        'feature_function': 'derl.utils.similarity.geom_orientations_from_xml',
        'seed_policy': 'preserve official unseeded calls; cfg.RNG_SEED is metadata only',
        'texture_policy': 'unmodified official XML and MuJoCo compilation',
    }


def setup_worker(raw_root, population=500000, min_limbs=4, max_limbs=10,
                 rng_seed=3429):
    """Configure one CPU worker for the original per-body function.

    raw_root is the ft directory containing xml/ and unimal_init/. This function
    changes cwd in the worker process to the official derl directory; callers
    should use a process pool, not a shared multithreaded process.
    """
    global RAW_ROOT
    if int(min_limbs) >= int(max_limbs):
        # The upstream limb_count_pop_init unpacks a three-element range.
        raise ValueError('Official callable requires a non-degenerate limb range')
    RAW_ROOT = Path(raw_root).resolve()
    RAW_ROOT.mkdir(parents=True, exist_ok=True)
    for folder in ['xml', 'unimal_init', '.incremental_claims']:
        (RAW_ROOT / folder).mkdir(parents=True, exist_ok=True)
    os.chdir(str(DERL_ROOT))
    _load_official()
    from derl.config import cfg
    cfg.defrost()
    cfg.merge_from_file(str(DERL_ROOT / 'configs/evo/ft.yml'))
    cfg.OUT_DIR = str(RAW_ROOT)
    cfg.RNG_SEED = int(rng_seed)
    cfg.EVO.INIT_POPULATION_SIZE = int(population)
    cfg.LIMB.NUM_LIMBS_RANGE = [int(min_limbs), int(max_limbs), 1]
    cfg.freeze()
    # Intentionally no random.seed / np.random.seed / torch.manual_seed call.
    # Intentionally no monkeypatch to the morphology or MuJoCo implementation.


def _error(body_id, message, kind, **extra):
    return dict(status='error', body_id=str(body_id), error=str(message),
                error_kind=kind, **extra)


def inspect_existing(xml_path, pkl_path=None):
    """Read an original paired body without changing it or its stable ID.

    XML and PKL snapshots, ID/path stem, morphology size, actuator count, and
    stability across MuJoCo compilation are checked. Missing/partial inputs are
    retained and flagged; only a successful result counts as a valid candidate.
    """
    started = time.monotonic()
    xml_path = Path(xml_path).resolve()
    body_id = xml_path.stem
    if pkl_path is None:
        pkl_path = xml_path.parent.parent / 'unimal_init' / (body_id + '.pkl')
    pkl_path = Path(pkl_path).resolve()
    if xml_path.suffix != '.xml' or pkl_path.suffix != '.pkl' or pkl_path.stem != body_id:
        return _error(body_id, 'XML/PKL extensions or stable IDs differ', 'id_mismatch',
                      xml=str(xml_path), pkl=str(pkl_path))
    if not xml_path.is_file() or not pkl_path.is_file():
        return _error(body_id, 'XML or PKL is missing; raw inputs preserved', 'incomplete_pair',
                      xml=str(xml_path), pkl=str(pkl_path), retryable=True)
    try:
        xml_bytes, pkl_bytes = xml_path.read_bytes(), pkl_path.read_bytes()
        if not xml_bytes or not pkl_bytes:
            return _error(body_id, 'XML or PKL is empty; raw inputs preserved', 'incomplete_pair',
                          xml=str(xml_path), pkl=str(pkl_path), retryable=True)
        state = pickle.loads(pkl_bytes)
        recorded_xml = state.get('xml_path')
        if recorded_xml and Path(recorded_xml).stem != body_id:
            raise ValueError('PKL original XML stable ID differs')
        from lxml import etree
        tree = etree.fromstring(xml_bytes)
        limb_bodies = [element for element in tree.iter('body')
                       if element.get('name', '').startswith('limb/')]
        limb_count = int(state['num_limbs'])
        if len(limb_bodies) != limb_count:
            raise ValueError('XML/PKL limb counts differ')
        actuator = tree.find('actuator')
        motors = [] if actuator is None else list(actuator.findall('motor'))
        if len(motors) != int(state['dof']):
            raise ValueError('XML/PKL motor counts differ')
        if OFFICIAL_ORIENTATIONS is None:
            _load_official()
        feature_id, values = OFFICIAL_ORIENTATIONS(str(xml_path))
        import numpy as np
        orientations = np.asarray(values, dtype=np.float64)
        if feature_id != body_id:
            raise ValueError('Official orientation reader returned a different stable ID')
        if orientations.shape != (limb_count, 9) or not np.isfinite(orientations).all():
            raise ValueError('Official orientations are nonfinite or have inconsistent shape')
        xml_sha, pkl_sha = _sha_bytes(xml_bytes), _sha_bytes(pkl_bytes)
        if _sha_bytes(xml_path.read_bytes()) != xml_sha or _sha_bytes(pkl_path.read_bytes()) != pkl_sha:
            return _error(body_id, 'Input changed while compiling; raw inputs preserved', 'unstable_input',
                          xml=str(xml_path), pkl=str(pkl_path), retryable=True)
        return dict(status='ok', body_id=body_id, xml=str(xml_path), pkl=str(pkl_path),
                    xml_sha256=xml_sha, pkl_sha256=pkl_sha,
                    xml_bytes=len(xml_bytes), pkl_bytes=len(pkl_bytes),
                    num_limbs=limb_count, num_actuators=len(motors),
                    orientations=orientations.tolist(), is_existing=True,
                    inspect_seconds=time.monotonic()-started, source=dict(SOURCE_INFO))
    except (EOFError, pickle.UnpicklingError) as exc:
        return _error(body_id, str(exc), 'incomplete_pickle', xml=str(xml_path),
                      pkl=str(pkl_path), retryable=True, traceback=traceback.format_exc())
    except Exception as exc:
        return _error(body_id, str(exc), 'invalid_pair_or_physics', xml=str(xml_path),
                      pkl=str(pkl_path), retryable=False, traceback=traceback.format_exc())


def generate_one(index, body_id):
    """Call the unchanged official function once, never overwriting raw data.

    Each attempted ID receives a durable exclusive claim. A cancelled or failed
    attempt retains every XML/PKL byte that the official writer produced. The
    caller can inspect/adopt complete uncommitted pairs on resume, or allocate a
    new ID for an incomplete attempt; this function never reuses a claimed ID.
    No signal handler is installed: process termination is the caller's policy.
    """
    if RAW_ROOT is None or OFFICIAL_GENERATOR is None:
        raise RuntimeError('Call setup_worker before generate_one')
    index = int(index)
    body_id = str(body_id)
    if index < 0 or not re.fullmatch(r'[A-Za-z0-9_-]+', body_id):
        return _error(body_id, 'Unsafe body ID or negative candidate index', 'unsafe_id')
    xml_path = RAW_ROOT / 'xml' / (body_id + '.xml')
    pkl_path = RAW_ROOT / 'unimal_init' / (body_id + '.pkl')
    if xml_path.exists() or pkl_path.exists():
        return _error(body_id, 'Raw body already exists; refusing overwrite', 'id_collision',
                      xml=str(xml_path), pkl=str(pkl_path))
    claim = RAW_ROOT / '.incremental_claims' / (body_id + '.json')
    started, cpu_started = time.monotonic(), time.process_time()
    record = dict(status='claimed', body_id=body_id, index=index,
                  pid=os.getpid(), started_unix=time.time())
    try:
        # O_EXCL also protects against accidental duplicate IDs in concurrent
        # dispatcher submissions. Keep this record even on a failed attempt.
        with claim.open('x') as handle:
            json.dump(record, handle, sort_keys=True)
            handle.flush()
            os.fsync(handle.fileno())
    except FileExistsError:
        return _error(body_id, 'Candidate ID was already claimed; refusing reuse',
                      'id_collision', claim=str(claim))
    try:
        if xml_path.exists() or pkl_path.exists():
            raise FileExistsError('Raw body appeared after claim; refusing overwrite')
        returned = OFFICIAL_GENERATOR(index, body_id)
        if returned != body_id:
            raise RuntimeError('Official generator returned a different ID')
        result = inspect_existing(xml_path, pkl_path)
        result.update(index=index, is_existing=False,
                      generation_seconds=time.monotonic()-started,
                      generation_cpu_seconds=time.process_time()-cpu_started,
                      claim=str(claim))
        record.update(status='completed' if result['status'] == 'ok' else 'error',
                      ended_unix=time.time(), error=result.get('error'))
        _atomic_json(claim, record)
        return result
    except Exception as exc:
        result = _error(body_id, str(exc), 'generation_error', index=index,
                        xml=str(xml_path), pkl=str(pkl_path), claim=str(claim),
                        generation_seconds=time.monotonic()-started,
                        generation_cpu_seconds=time.process_time()-cpu_started,
                        traceback=traceback.format_exc())
        record.update(status='error', ended_unix=time.time(), error=result['error'])
        _atomic_json(claim, record)
        return result


def iter_bounded(pool, candidates, max_pending):
    """Yield generated results in candidate order with bounded queued work.

    candidates yields (index, body_id). On interruption this helper cancels no
    files and sends no signals; the parent orchestrator must checkpoint its
    ledger and close/terminate its own process pool according to its stop policy.
    """
    from collections import deque
    source = iter(candidates)
    pending = deque()
    limit = int(max_pending)
    if limit <= 0:
        raise ValueError('max_pending must be positive')
    for _ in range(limit):
        try:
            candidate = next(source)
        except StopIteration:
            break
        pending.append(pool.apply_async(generate_one, candidate))
    while pending:
        result = pending.popleft().get()
        yield result
        try:
            candidate = next(source)
        except StopIteration:
            continue
        pending.append(pool.apply_async(generate_one, candidate))
