"""Full F2F-100 input coverage for OpenVA."""
import json
from pathlib import Path

DATASET = Path(__file__).resolve().parents[1] / 'datasets/flashav2av_f2f_100/cases.jsonl'


def load_suite(path=DATASET):
    cases = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    expected = {f'F2F{i:03d}' for i in range(1, 101)}
    if len(cases) != 100 or {c['case_id'] for c in cases} != expected:
        raise ValueError('OpenVA requires all 100 cases, F2F001–F2F100; partial manifests are not accepted.')
    canonical = [json.loads(line) for line in DATASET.read_text().splitlines() if line.strip()]
    expected_turns = {c['case_id']: [t['turn_id'] for t in c['turns']] for c in canonical}
    if sum(len(c['turns']) for c in cases) != 552 or any(
            [t['turn_id'] for t in c['turns']] != expected_turns[c['case_id']] for c in cases):
        raise ValueError('OpenVA requires the full 552-turn schedule; truncated cases are not accepted.')
    return sorted(cases, key=lambda c: c['case_id'])


def audit_run(run_dir, require_all_turns=False):
    """Require a result for each case, retain failed/unsupported outcomes in coverage."""
    run_dir = Path(run_dir)
    cases = load_suite()
    rows = []
    for case in cases:
        path = run_dir/'cases'/case['case_id']/'result.json'
        result = json.loads(path.read_text()) if path.is_file() else None
        if result and result.get('case_id') != case['case_id']:
            raise ValueError(f'Case ID mismatch in {path}')
        expected = {t['turn_id'] for t in case['turns']}
        recorded_list = [t['turn_id'] for t in (result or {}).get('turns', [])]
        recorded = set(recorded_list)
        if len(recorded_list) != len(recorded) or not recorded <= expected:
            raise ValueError(f'Duplicate or unexpected turns in {path}')
        rows.append({'case_id': case['case_id'], 'status': (result or {}).get('status', 'missing'),
                     'result_present': result is not None,
                     'media_present': (path.parent/'media.mp4').is_file(),
                     'events_present': (path.parent/'events.jsonl').is_file(),
                     'expected_turns': len(expected), 'recorded_turns': len(recorded),
                     'missing_turn_ids': sorted(expected-recorded)})
    report = {'scope': 'OpenVA full F2F-100 input suite', 'expected_cases': 100,
              'expected_turns': 552, 'cases_with_results': sum(r['result_present'] for r in rows),
              'recorded_turns': sum(r['recorded_turns'] for r in rows), 'cases': rows,
              'note': 'Recorded input coverage is not a count of valid metric scores.'}
    if run_dir.is_dir():
        (run_dir/'openva_coverage.json').write_text(json.dumps(report, indent=2)+'\n')
    missing = [r['case_id'] for r in rows if not r['result_present']]
    if missing:
        raise ValueError(f'Incomplete OpenVA run: {100-len(missing)}/100 cases. Missing: '+', '.join(missing))
    if require_all_turns and report['recorded_turns'] != 552:
        raise ValueError(f"Full multi-turn workload required: {report['recorded_turns']}/552 turns recorded; see openva_coverage.json")
    truncated_success = [r['case_id'] for r in rows
                         if r['status'] in {'pass', 'complete'} and r['missing_turn_ids']]
    if truncated_success:
        raise ValueError('Successful cases have truncated turn records: '+', '.join(truncated_success))
    return report
