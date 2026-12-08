#!/usr/bin/env python3
"""Generate available paper figures from compact frozen-score extracts.

Run from the repository root in an environment with matplotlib. The source
extract is versioned with source file hashes and can be used from a Git checkout.
"""
import argparse
import hashlib
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser()
parser.add_argument('--scores', type=Path, default=Path('figures/paper_closure/frozen_macro_scores.json'))
parser.add_argument('--output', type=Path, default=Path('figures/paper_closure'))
args = parser.parse_args()
args.output.mkdir(parents=True, exist_ok=True)
inputs = {}

def read(path):
    raw = path.read_bytes()
    inputs[str(path)] = hashlib.sha256(raw).hexdigest()
    return json.loads(raw)

compact = read(args.scores)

def metric(group, condition, k):
    scores = group['clean'] if condition == 'clean' else group['controls'][condition]
    return scores[str(k)]['nll']['macro_mean']

plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, layout='constrained')
for ax, arch in zip(axes, ['qwen', 'scratch']):
    group = compact['data'][arch]['summary']['common_cohort']['heldout_transfer']
    for condition, label, style in [('clean', 'Relevant', '-o'), ('token_matched_foreign', 'Foreign', '--s'), ('corrupted_outcomes', 'Inverted outcomes', ':^'), ('corrupted_trajectories', 'Shuffled', '-.d')]:
        ks = [0, 4, 8] if condition == 'clean' else [4, 8]
        ax.plot(ks, [metric(group, condition, k) for k in ks], style, label=label)
    ax.set(title=arch.title(), xlabel='Demonstration games', xticks=[0, 4, 8])
axes[0].set_ylabel('Nine-rule macro NLL (R32)')
axes[1].legend(fontsize=8)
fig.suptitle('K≤8 training · three-seed aggregate, mixed runtimes')
fig.savefig(args.output / 'fig3_exposure_controls.pdf', metadata={'CreationDate': None})
plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, layout='constrained')
for ax, slots, name in zip(axes, [(6, 8), (7, 9)], ['Qwen', 'Scratch']):
    for slot in slots:
        score = compact['data'][f'slot{slot}']
        group = score['summary']['common_cohort']['compositional_transfer']
        material = metric(group, 'clean', 0) + score['material_comparison']['paired_nll_gain']['clean']['0']['macro_mean']
        line, = ax.plot([0, 4, 8], [metric(group, 'clean', k) for k in [0, 4, 8]], '-o', label=f'Slot {slot}, clean')
        ax.plot([4, 8], [metric(group, 'token_matched_foreign', k) for k in [4, 8]], '--', color=line.get_color(), label=f'Slot {slot}, foreign')
    ax.axhline(material, color='black', linestyle=':', label='Material')
    ax.set(title=name, xlabel='Demonstration games', xticks=[0, 4, 8])
axes[0].set_ylabel('Composition macro NLL (R32)')
axes[1].legend(fontsize=8)
fig.suptitle('Unseen rule compositions · one seed per slot')
fig.savefig(args.output / 'fig5_compositions.pdf', metadata={'CreationDate': None})
plt.close(fig)
manifest = {'inputs_sha256': inputs, 'original_sources': compact['sources'], 'outputs': ['fig3_exposure_controls.pdf', 'fig5_compositions.pdf'], 'pending': {'fig1': 'benchmark schematic', 'fig2': 'held-out transfer and calibration', 'fig4': 'token-matched evaluations', 'fig6': 'causal ablation or K=1 pilot', 'tables_1_to_4': 'assemble after final results freeze', 'composition_replication': 'seeds 123 and 456', 'numbered_shuffle_three_seed': 'available format audit is one seed per slot'}, 'notes': ['Figure 3 shows R32 scores; the R256 entropy floor is intentionally omitted because the cohorts and targets differ.', 'Material reference is recovered from the saved paired Material minus model NLL and clean model NLL.']}
(args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
