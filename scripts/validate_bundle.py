"""Validate all 100-case input/audio mappings without a GPU."""
import hashlib
import json
import wave
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    data = ROOT/'datasets/flashav2av_f2f_100'
    cases = [json.loads(s) for s in (data/'cases.jsonl').read_text().splitlines()]
    rows = [json.loads(s) for s in (data/'audio_fixed_natural_v1/manifest.jsonl').read_text().splitlines()]
    keys = {(c['case_id'], t['turn_id']) for c in cases for t in c['turns']}
    assert len(cases)==100 and len(keys)==552 and len(rows)==552
    assert keys=={(r['case_id'], r['turn_id']) for r in rows}
    for r in rows:
        p = data/'audio_fixed_natural_v1'/r['path']
        assert digest(p)==r['sha256'], str(p)
        with wave.open(str(p)) as w:
            assert (w.getframerate(), w.getnchannels(), w.getsampwidth())==(16000, 1, 2)
    print('Dataset: 100 cases / 552 turns; all WAV hashes and formats verified')
    print(dict(Counter(r['audio_kind'] for r in rows)))


if __name__ == '__main__':
    main()
