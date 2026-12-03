import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.openva_scope import audit_run, load_suite
from scripts import evaluate_openva_full
from scripts.summarize_fullstack_memory_ablation import summarize_variant


class FullScopeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.cases = load_suite()

    def tearDown(self):
        self.tmp.cleanup()

    def populate(self, cases=None, first_only=False):
        for case in self.cases if cases is None else cases:
            p = self.root/'cases'/case['case_id']/'result.json'
            p.parent.mkdir(parents=True)
            turns = case['turns'][:1] if first_only else case['turns']
            p.write_text(json.dumps({'case_id': case['case_id'], 'status': 'pass',
                                    'started_at': '2026-12-02T10:00:01+08:00',
                                    'elapsed_seconds': 2,
                                    'turns': [{'turn_id': t['turn_id']} for t in turns]}))

    def test_full_coverage(self):
        self.populate()
        report = audit_run(self.root, require_all_turns=True)
        self.assertEqual(report['cases_with_results'], 100)
        self.assertEqual(report['recorded_turns'], 552)

    def test_missing_case_reported(self):
        self.populate(self.cases[:20])
        with self.assertRaisesRegex(ValueError, '20/100'):
            audit_run(self.root)
        self.assertTrue((self.root/'openva_coverage.json').is_file())

    def test_first_turn_only_rejected_for_memory(self):
        self.populate(first_only=True)
        with self.assertRaisesRegex(ValueError, '100/552'):
            summarize_variant(self.root, [c['case_id'] for c in self.cases], 0)

    def test_truncated_success_not_full_scoring(self):
        self.populate(first_only=True)
        with self.assertRaisesRegex(ValueError, 'truncated turn records'):
            audit_run(self.root)

    def test_failed_case_still_in_coverage(self):
        self.populate()
        p = self.root/'cases/F2F001/result.json'
        r = json.loads(p.read_text()); r.update(status='fail', turns=[])
        p.write_text(json.dumps(r))
        report = audit_run(self.root)
        self.assertEqual(report['cases_with_results'], 100)
        self.assertEqual(report['cases'][0]['status'], 'fail')
        self.assertEqual(report['recorded_turns'], 546)

    def test_partial_manifest_rejected(self):
        p = self.root/'cases.jsonl'
        p.write_text(''.join(json.dumps(c)+'\n' for c in self.cases[:20]))
        with self.assertRaisesRegex(ValueError, '100 cases'):
            load_suite(p)

    def test_avsync_uses_all_turns(self):
        self.populate()
        with patch('sys.argv', ['evaluate_openva_full.py', '--run-dir', str(self.root), '--stage', 'avsync']), \
                patch.object(evaluate_openva_full.subprocess, 'run') as run:
            evaluate_openva_full.main()
        command = run.call_args.args[0]
        self.assertIn('full-turns', command)
        self.assertNotIn('--case-ids', command)

    def test_memory_uses_whole_case_window(self):
        self.populate()
        (self.root/'run.json').write_text(json.dumps({'started_at': '2026-12-02T10:00:00+08:00'}))
        (self.root/'gpu_memory.csv').write_text(
            '0,2026/12/02 09:59:59.000000,100\n'
            '0,2026/12/02 10:00:01.000000,500\n'
            '0,2026/12/02 10:00:02.500000,900\n')
        result = summarize_variant(self.root, [c['case_id'] for c in self.cases], 0)
        self.assertEqual(result['turn_count'], 552)
        self.assertEqual(result['attributed_peak_mib'], 800)


if __name__ == '__main__':
    unittest.main()
