"""Render figures from pulled sweep results into igen_emergent/figures/.

Usage: python make_figures.py [--results "Step 1/results"] [--out figures]

Each sweep is plotted in its own panel: sweeps ran on different world versions
(see docs/OBS.md), so levels are only comparable within a panel.
"""
import argparse
import glob
import json
import os
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))          # igen_emergent/

SWEEPS = [('sweep3_remote', 'sweep 3'), ('sweep4_remote', 'sweep 4'),
          ('sweep5_remote', 'sweep 5'), ('validate_remote', 'validate'),
          ('final_remote', 'final'), ('eta_remote', 'eta lever'),
          ('q1_remote/decisive', 'decisive (per-env)'),
          ('q1_remote/capabilities', 'capabilities')]
RUN_RE = re.compile(r'^[a-z_]+_seed\d+\.json$')


def load_sweep(path):
    """{arm: [run dict with optional 'criteria'/'probes']}"""
    arms = {}
    for arm_dir in sorted(glob.glob(os.path.join(path, '*'))):
        arm = os.path.basename(arm_dir)
        if not os.path.isdir(arm_dir) or arm in ('logs', 'specs'):
            continue
        runs = []
        for f in sorted(os.listdir(arm_dir)):
            if not RUN_RE.match(f):
                continue
            r = json.load(open(os.path.join(arm_dir, f)))
            stem = f[:-5]
            for extra in ('criteria', 'probes'):
                p = os.path.join(arm_dir, f'{stem}_{extra}.json')
                if os.path.exists(p):
                    r[extra] = json.load(open(p))
            runs.append(r)
        if runs:
            arms[arm] = runs
    return arms


def dots(ax, xs, vals, color):
    ax.scatter(xs + np.random.uniform(-0.12, 0.12, len(vals)), vals, s=12,
               color='k', zorder=3, alpha=0.7)


def fig_levels(sweeps, out):
    n = len(sweeps)
    fig, axes = plt.subplots(2, (n + 1) // 2, figsize=(4.2 * ((n + 1) // 2), 8))
    for ax, (name, arms) in zip(axes.flat, sweeps):
        names = list(arms)
        for i, a in enumerate(names):
            v = np.array([r['deployed']['level'] for r in arms[a]])
            ax.errorbar(i, v.mean(), yerr=v.std(), fmt='s', ms=7, capsize=4,
                        color='C0' if 'vanilla' not in a else 'C7')
            dots(ax, np.full(len(v), i, float), v, 'k')
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=50, ha='right', fontsize=7)
        ax.set_title(name, fontsize=10)
        ax.set_ylabel('deployed level (higher = better)')
    for ax in list(axes.flat)[n:]:
        ax.axis('off')
    fig.suptitle('Deployed child performance per arm (squares: mean ± sd, dots: seeds)')
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'fig1_levels_by_sweep.png'), dpi=140)
    plt.close(fig)


def fig_per_gen(sweeps, out):
    n = len(sweeps)
    fig, axes = plt.subplots(2, (n + 1) // 2, figsize=(4.2 * ((n + 1) // 2), 7))
    for ax, (name, arms) in zip(axes.flat, sweeps):
        for a, runs in arms.items():
            g = np.array([[p['perf'] for p in r['per_gen']] for r in runs
                          if len(r['per_gen']) == len(runs[0]['per_gen'])])
            m = g.mean(0)
            ax.plot(range(len(m)), m, marker='o', ms=3, label=a)
            if len(g) > 1:
                ax.fill_between(range(len(m)), m - g.std(0), m + g.std(0), alpha=0.12)
        ax.set_title(name, fontsize=10)
        ax.set_xlabel('generation')
        ax.set_ylabel('best perf in generation')
        ax.legend(fontsize=6)
    for ax in list(axes.flat)[n:]:
        ax.axis('off')
    fig.suptitle('Dynasty progress across generations (mean ± sd over seeds)')
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'fig2_per_generation.png'), dpi=140)
    plt.close(fig)


def fig_training_curves(sweeps, out):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    wanted = dict(sweeps)
    for sweep in ('validate', 'decisive (per-env)'):
        for a, runs in wanted.get(sweep, {}).items():
            xs, ys = [], []
            for r in runs:
                off = 0
                x, y = [], []
                for c in r['curves']:
                    x += [off + s for s in c['steps']]
                    y += c['perf']
                    off = x[-1]
                xs.append(x)
                ys.append(y)
            L = min(map(len, ys))
            y = np.array([v[:L] for v in ys])
            ax.plot(np.array(xs[0][:L]) / 1e6, y.mean(0), label=f'{sweep}: {a}')
    ax.set_xlabel('environment steps (M), generations concatenated')
    ax.set_ylabel('eval perf')
    ax.set_title('Training curves (mean over seeds)')
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'fig3_training_curves.png'), dpi=140)
    plt.close(fig)


def fig_affect_trace(traces_path, out, env=0, T=400):
    t = np.load(traces_path)
    z = t['z'][:T, env]
    fig, axes = plt.subplots(5, 1, figsize=(11, 8), sharex=True,
                             gridspec_kw={'height_ratios': [3, 1, 1, 1, 1]})
    for d in range(z.shape[1]):
        axes[0].plot(z[:, d], lw=1, label=f'z[{d}]')
    axes[0].set_ylabel('affect z')
    axes[0].legend(fontsize=7, ncol=4)
    lat = t['latent'][:T, env]
    for ax in axes:
        for s in np.where(t['rebirth'][:T, env] > 0)[0]:
            ax.axvline(s, color='r', lw=0.8, alpha=0.6)
    axes[1].plot(t['Dtil'][:T, env], color='C4'); axes[1].set_ylabel('drive')
    axes[2].plot(t['bm_err'][:T, env], color='C5'); axes[2].set_ylabel('body-model\nerror')
    axes[3].plot(t['contact'][:T, env], color='C3', label='hazard contact')
    axes[3].plot(t['ate'][:T, env], color='C2', label='ate')
    axes[3].legend(fontsize=7); axes[3].set_ylabel('events')
    axes[4].step(range(T), lat, color='k'); axes[4].set_ylabel('latent\nregime')
    axes[4].set_xlabel('step (red lines: death → rebirth)')
    fig.suptitle(f'Emergent affect bottleneck z over one life history (env {env}, per-env parent, seed 0)')
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'fig4_affect_trace.png'), dpi=140)
    plt.close(fig)


def _probe_runs(sweeps):
    for name, arms in sweeps:
        for a, runs in arms.items():
            rs = [r for r in runs if 'probes' in r and 'criteria' in r]
            if rs:
                yield f'{name}: {a}', rs


def fig_lesion(sweeps, out):
    rows = list(_probe_runs(sweeps))
    if not rows:
        return
    conds = ['base', 'zero', 'shuffle']
    states = ['hungry', 'mid', 'full']
    nc = min(5, len(rows)); nr = (len(rows) + nc - 1) // nc
    fig, axes = plt.subplots(nr, nc, figsize=(3.6 * nc, 3.4 * nr), sharey=True, squeeze=False)
    for ax in axes.flat[len(rows):]:
        ax.axis('off')
    for ax, (label, rs) in zip(axes.flat, rows):
        for j, c in enumerate(conds):
            v = np.array([[r['probes']['C5'][c]['behaviors'][f'food_approach_{s}'] for s in states]
                          for r in rs])
            ax.errorbar(range(3), v.mean(0), yerr=v.std(0), marker='o', capsize=3, label=c)
        ax.set_xticks(range(3)); ax.set_xticklabels(states)
        ax.set_title(label, fontsize=8)
        ax.set_xlabel('energy state')
    for r in range(nr):
        axes[r, 0].set_ylabel('P(approach food)')
    axes[0, 0].legend(fontsize=7)
    fig.suptitle('C5 lesion: hunger-dependent food approach with z intact, zeroed, or shuffled')
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'fig5_z_lesion.png'), dpi=140)
    plt.close(fig)


def fig_transfer(sweeps, out):
    rows = list(_probe_runs(sweeps))
    if not rows:
        return
    conds = ['base', 'plane_perm', 'action_perm', 'mirror']
    fig, ax = plt.subplots(figsize=(max(7, 1.4 * len(rows)), 4))
    w = 0.8 / len(conds)
    for j, c in enumerate(conds):
        m, s = [], []
        for _, rs in rows:
            v = np.array([r['probes']['B3'][c]['mean_life'] / r['probes']['B3']['base']['mean_life']
                          for r in rs])
            m.append(v.mean()); s.append(v.std())
        ax.bar(np.arange(len(rows)) + j * w, m, w, yerr=s, capsize=2, label=c)
    ax.axhline(1, color='k', lw=0.6)
    ax.set_xticks(np.arange(len(rows)) + 0.4 - w / 2)
    ax.set_xticklabels([r[0] for r in rows], rotation=30, ha='right', fontsize=7)
    ax.set_ylabel('life ratio vs unperturbed world')
    ax.set_title('B3 isomorphic transfer: survival after relabelling objects / actions / mirroring')
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'fig6_isomorphic_transfer.png'), dpi=140)
    plt.close(fig)


def fig_criteria(sweeps, out):
    rows = list(_probe_runs(sweeps))
    if not rows:
        return
    stats = [('C1 slowness ρ(z)', lambda c: c['C1']['rho_z']),
             ('C3 |partial corr|', lambda c: c['C3']['abs_partial_corr']),
             ('B5 corr food value vs poor regime', lambda c: c['B5']['corr_food_value_vs_poor']),
             ('B5 corr hazard harm vs fragile', lambda c: c['B5']['corr_hazard_harm_vs_fragile'])]
    fig, axes = plt.subplots(1, len(stats), figsize=(4.2 * len(stats), 4), sharey=True)
    for ax, (t, fn) in zip(axes, stats):
        for i, (label, rs) in enumerate(rows):
            v = np.array([fn(r['criteria']) for r in rs], float)
            ax.barh(i, np.nanmean(v), xerr=np.nanstd(v), color='C0', alpha=0.6, capsize=2)
            ax.scatter(v, np.full(len(v), i), s=10, color='k', zorder=3)
        ax.axvline(0, color='k', lw=0.6)
        ax.set_title(t, fontsize=9)
    axes[0].set_yticks(range(len(rows)))
    axes[0].set_yticklabels([r[0] for r in rows], fontsize=7)
    fig.suptitle('Emergence criteria and latent-regime belief (per seed)')
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'fig7_criteria.png'), dpi=140)
    plt.close(fig)


def fig_parent_knobs(run_path, out):
    r = json.load(open(run_path))
    names = ['entropy', 'lr mult', 'gamma', 'eta_obj']
    k, off, bounds = [], 0, []
    for gen in r['logs']:
        for e in gen:
            if 'knobs' in e:
                k.append(e['knobs'])
        bounds.append(len(k))
    k = np.array(k)
    if not len(k):
        return
    fig, axes = plt.subplots(1, k.shape[1], figsize=(3.3 * k.shape[1], 3))
    for i, ax in enumerate(axes):
        ax.plot(k[:, i])
        for b in bounds[:-1]:
            ax.axvline(b, color='gray', ls=':', lw=0.8)
        ax.set_title(names[i] if i < len(names) else f'knob {i}', fontsize=9)
        ax.set_xlabel('logged update (dotted: new generation)')
    fig.suptitle('Parent knob choices over the dynasty (per-env parent, env-mean, seed 0)')
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'fig8_parent_knobs.png'), dpi=140)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default=os.path.join(ROOT, 'Step 1', 'results'))
    ap.add_argument('--out', default=os.path.join(ROOT, 'figures'))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    np.random.seed(0)
    sweeps = [(label, load_sweep(os.path.join(a.results, d))) for d, label in SWEEPS]
    sweeps = [(l, s) for l, s in sweeps if s]
    fig_levels(sweeps, a.out)
    fig_per_gen(sweeps, a.out)
    fig_training_curves(sweeps, a.out)
    probe_sweeps = [s for s in sweeps if s[0] in ('decisive (per-env)', 'capabilities', 'sweep 5')]
    fig_lesion(probe_sweeps, a.out)
    fig_transfer(probe_sweeps, a.out)
    fig_criteria(probe_sweeps, a.out)
    tr = os.path.join(a.results, 'q1_remote', 'decisive', 'per_env', 'emergent_seed0_traces.npz')
    if os.path.exists(tr):
        fig_affect_trace(tr, a.out)
    run = os.path.join(a.results, 'q1_remote', 'decisive', 'per_env', 'emergent_seed0.json')
    if os.path.exists(run):
        fig_parent_knobs(run, a.out)
    print('wrote', sorted(os.listdir(a.out)))


if __name__ == '__main__':
    main()
