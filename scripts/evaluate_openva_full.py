"""Evaluate the full OpenVA F2F-100 run."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

try:
    from .openva_scope import audit_run
except ImportError:
    from openva_scope import audit_run

SCRIPTS = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--stage', choices=['media', 'identity', 'avsync', 'latency', 'motion', 'listener'], required=True)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--avatar-reference', type=Path)
    p.add_argument('--default-voice', type=Path)
    p.add_argument('--media-metrics', default='wer,lse,vbench')
    p.add_argument('--identity-metrics', default='face,voice')
    p.add_argument('--listener-active', type=Path, help='All valid listening intervals from the full run')
    p.add_argument('--judge-model', type=Path, help='Local Qwen2-VL model directory')
    a = p.parse_args()
    run = a.run_dir.resolve()
    audit_run(run)
    metadata_path = run/'run.json'
    metadata = json.loads(metadata_path.read_text()) if metadata_path.is_file() else {}
    if a.stage != 'latency' and metadata.get('latency_only'):
        p.error('Media scoring requires full responses; this run used --latency-only.')
    # No case selector: every metric receives the full OpenVA run.
    commands = {
        'media': ['evaluate_f2f_metrics.py', '--run-dir', str(run), '--metrics', a.media_metrics,
                  '--include-terminal-results', '--device', a.device, '--wer-asr-device', a.device],
        'identity': ['evaluate_f2f_identity_motion.py', '--run-dir', str(run),
                     '--metrics', a.identity_metrics, '--device', a.device],
        'avsync': ['evaluate_openva_avsync.py', '--run-dir', str(run),
                   '--sampling-mode', 'full-turns', '--device', a.device],
        'latency': ['summarize_first_vs_middle_latency.py', str(run)],
        'motion': ['evaluate_motion_diversity.py', '--run-dir', str(run)],
    }
    if a.stage == 'listener':
        if not a.listener_active or not a.judge_model:
            p.error('--stage listener requires --listener-active and --judge-model')
        commands['listener'] = ['evaluate_listener_naturalness_local.py',
                               '--listener-active', str(a.listener_active.resolve()),
                               '--model', str(a.judge_model.resolve()), '--device', a.device]
    command = commands[a.stage]
    if a.stage == 'identity':
        for flag in ('avatar_reference', 'default_voice'):
            if getattr(a, flag):
                command += ['--'+flag.replace('_', '-'), str(getattr(a, flag).resolve())]
    if a.stage == 'latency':
        # Build the aggregate from authoritative per-case records, avoiding a
        # stale/partial results.jsonl or duplicate entries after resume.
        records = [json.loads(path.read_text()) for path in sorted((run/'cases').glob('F2F*/result.json'))
                   if path.parent.name in {f'F2F{i:03d}' for i in range(1, 101)}]
        (run/'results.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in records))
    subprocess.run([sys.executable, str(SCRIPTS/command[0]), *command[1:]], check=True)


if __name__ == '__main__':
    main()
