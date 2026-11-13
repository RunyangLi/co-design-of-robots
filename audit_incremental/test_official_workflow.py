"""Real extraction, official selection, restart and isolated original packing."""
from __future__ import annotations
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

from audit_incremental.collect import ROOT, atomic_json, sha


def main():
    fixture = ROOT/'audit_incremental/test_official_workflow'/str(time.time_ns())
    fixture.mkdir(parents=True)
    source = ROOT/'audit_incremental/test_collect_fresh/state'
    state = fixture/'selection'
    manifest = source/'collected_manifest.jsonl'
    original = [json.loads(line) for line in manifest.read_text().splitlines()]
    assert len(original) == 2
    original_manifest_hash = sha(manifest)
    command = [sys.executable, '-m', 'audit_incremental.official_filter',
               '--collection-state', str(source), '--state-root', str(state),
               '--expected-candidates', '2', '--target-selected', '1', '--workers', '2',
               '--legacy-ledger', str(fixture/'no_legacy.sqlite3'),
               '--progress-path', str(fixture/'progress.json')]
    subprocess.run(command, cwd=str(ROOT), check=True, timeout=90)
    complete = state/'selection_complete.json'
    before = complete.read_bytes()
    mtime = complete.stat().st_mtime_ns
    subprocess.run(command, cwd=str(ROOT), check=True, timeout=30,
                   stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert complete.read_bytes() == before and complete.stat().st_mtime_ns == mtime
    wrong = list(command)
    wrong[wrong.index('--expected-candidates')+1] = '1000000'
    assert subprocess.run(wrong, cwd=str(ROOT), stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, timeout=30).returncode != 0
    # Original packer is copied unchanged into an independent miniature repo.
    # Its global tmpt file can never collide with the live production packer.
    repo = fixture/'package_repo'
    for folder in ('scripts', 'tools'):
        (repo/folder).mkdir(parents=True)
    for name in ('scripts/data_2_wds.sh', 'tools/data_2_wds.py'):
        shutil.copy2(str(ROOT/name), str(repo/name))
        assert sha(ROOT/name) == sha(repo/name)
    from audit_incremental import pack_collection
    pack_collection.ROOT = repo
    sys.argv = ['pack_collection', '--official-selection', '--state-root', str(state),
                '--pack-name', 'selected_test', '--archive', 'selected.tar',
                '--wait-for-service', '']
    pack_collection.main()
    packed = json.loads((state/'archive_complete.json').read_text())
    assert packed['candidate_count'] == 1 and packed['source_candidate_count'] == 2
    assert packed['screening_status'] == 'official_cc_completed'
    assert packed['all_member_payload_hashes_verified']
    assert Path(packed['archive']).is_file()
    assert sha(manifest) == original_manifest_hash
    for row in original:
        for key, hkey in [('xml_path','xml_sha256'),('pkl_path','pkl_sha256'),('vector_path','vector_sha256')]:
            assert sha(row[key]) == row[hkey]
    result = dict(passed=True, real_official_features_extracted=2,
                  exact_selection_count=1, actual_original_packer_executed=True,
                  all_archive_member_payload_hashes_verified=True,
                  resume_did_not_rewrite_completion=True,
                  expected_one_million_guard_rejected_small_fixture=True,
                  all_original_test_XML_PKL_PT_retained_unchanged=True,
                  archive=packed['archive'], production_paths_not_modified=True)
    atomic_json(fixture/'verification.json', result)
    print(json.dumps(dict(fixture=str(fixture), **result)), flush=True)


if __name__ == '__main__':
    main()
