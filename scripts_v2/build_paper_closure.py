#!/usr/bin/env python3
"""Build the currently available paper figures and tables from frozen extracts.

Run with a Python environment containing matplotlib, for example
``python scripts_v2/build_paper_closure.py --output /tmp/chess-paper``.
The default output is build/paper_closure. Existing generated paper figures and
frozen inputs are left untouched. Values are macro NLL in nats.
"""
import argparse
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCORES = ROOT / 'figures/paper_closure/frozen_macro_scores.json'


def macro(group, condition, k):
    scores = group['clean'] if condition == 'clean' else group['controls'][condition]
    return scores[str(k)]['nll']['macro_mean']


def write_csv(path, fields, rows):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scores', type=Path, default=DEFAULT_SCORES)
    parser.add_argument('--output', type=Path, default=ROOT / 'build/paper_closure')
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    scores_path = args.scores.resolve()
    raw = scores_path.read_bytes()
    data = json.loads(raw)['data']

    subprocess.run([sys.executable, str(ROOT / 'scripts_v2/paper_closure_figures.py'),
                    '--scores', str(scores_path), '--output', str(output)], check=True, cwd=ROOT)

    exposure = []
    conditions = ['clean', 'token_matched_foreign', 'corrupted_outcomes', 'corrupted_trajectories']
    for model in ('qwen', 'scratch'):
        group = data[model]['summary']['common_cohort']['heldout_transfer']
        for condition in conditions:
            for k in ([0, 4, 8] if condition == 'clean' else [4, 8]):
                exposure.append({'model': model, 'condition': condition, 'k': k,
                                 'macro_nll': format(macro(group, condition, k), '.10f'),
                                 'n_seeds': 3, 'cohort': 'nine exposed rules, R32'})
    write_csv(output / 'table_exposure.csv',
              ['model', 'condition', 'k', 'macro_nll', 'n_seeds', 'cohort'], exposure)

    composition = []
    for slot, model, train_k in [(6, 'qwen', 4), (7, 'scratch', 4),
                                 (8, 'qwen', 8), (9, 'scratch', 8)]:
        score = data[f'slot{slot}']
        group = score['summary']['common_cohort']['compositional_transfer']
        material = (macro(group, 'clean', 0)
                    + score['material_comparison']['paired_nll_gain']['clean']['0']['macro_mean'])
        for condition in conditions:
            for k in ([0, 4, 8] if condition == 'clean' else [4, 8]):
                composition.append({'slot': slot, 'model': model, 'training_max_k': train_k,
                                    'condition': condition, 'k': k,
                                    'macro_nll': format(macro(group, condition, k), '.10f'),
                                    'material_nll': format(material, '.10f'), 'n_seeds': 1,
                                    'cohort': 'three compositions, R32'})
    write_csv(output / 'table_compositions.csv',
              ['slot', 'model', 'training_max_k', 'condition', 'k', 'macro_nll',
               'material_nll', 'n_seeds', 'cohort'], composition)

    manifest = {'input_sha256': hashlib.sha256(raw).hexdigest(),
                'files': ['fig3_exposure_controls.pdf', 'fig5_compositions.pdf',
                          'table_exposure.csv', 'table_compositions.csv', 'manifest.json'],
                'scope': 'Available frozen macro scores only; remaining figures and tables require additional data.',
                'caveats': ['Exposure aggregates include seed 42 from an older runtime and layout.',
                            'Composition slots each use one seed.',
                            'Intervals and per-rule results are in the full archived scores.']}
    (output / 'build_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    print(f'Built figures and tables in {output}')


if __name__ == '__main__':
    main()
