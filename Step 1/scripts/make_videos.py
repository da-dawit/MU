"""Animate a recorded rollout: the grid world beside the agent's affect z and body.

Usage: python make_videos.py [--traces PATH] [--env 0] [--steps 240] [--out figures]

Reads an evaluate() trace file (*_traces.npz, not in git) and writes a GIF
(and an MP4 when ffmpeg is on PATH) to igen_emergent/figures/.
"""
import argparse
import os
import shutil

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import animation
from matplotlib.colors import ListedColormap
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
DEFAULT_TRACES = os.path.join(ROOT, 'Step 1', 'results', 'q1_remote', 'decisive', 'per_env',
                              'emergent_seed0_traces.npz')

# cell codes: 0 empty, 1 wall, 2 food, 3 hazard, 4 novel hazard, 5 agent
CMAP = ListedColormap(['#f7f7f2', '#555555', '#3aa655', '#d7263d', '#f49d37', '#1d4ed8'])
ACTIONS = ['up', 'down', 'left', 'right', 'stay']
SIDES = ['N', 'S', 'W', 'E']


def grid_frames(t, env, T):
    n = int(np.prod(t['planes_dim']))
    pl = np.unpackbits(t['planes_packed'][:T, env], axis=-1)[..., :n]
    pl = pl.reshape(T, *t['planes_dim'])            # (T, 5, G, G): agent, food, hazard, wall, novel
    g = np.zeros((T,) + pl.shape[2:], int)
    g[pl[:, 3] > 0] = 1
    g[pl[:, 1] > 0] = 2
    g[pl[:, 2] > 0] = 3
    g[pl[:, 4] > 0] = 4
    g[pl[:, 0] > 0] = 5
    return g


def render(traces, env, T, out, fps, keep_dead=4):
    t = np.load(traces)
    T = min(T, t['z'].shape[0])
    g = grid_frames(t, env, T)
    z = t['z'][:T, env]
    body = t['body'][:T, env]
    energy, dmg = body[:, 0], body[:, 1:5]
    ate, contact = t['ate'][:T, env], t['contact'][:T, env]
    rebirth, latent = t['rebirth'][:T, env], t['latent'][:T, env]
    k_nut, k_frag = t['k_nut'][:T, env], t['k_frag'][:T, env]
    acts = t['actions'][:T, env]
    terminal = t['terminal'][:T, env]
    # while dead the world blanks planes and body (dead_time steps); show the last
    # live observation dimmed with a countdown, and keep only keep_dead frames per span
    alive = t['mask'][:T, env] > 0
    last_live = np.zeros(T, int)
    for i in range(1, T):
        last_live[i] = i if alive[i] else last_live[i - 1]
    frames, run = [], 0
    for i in range(T):
        run = 0 if alive[i] else run + 1
        if alive[i] or run <= keep_dead:
            frames.append(i)
    respawn_at = np.full(T, -1)
    nxt = -1
    for i in range(T - 1, -1, -1):
        if alive[i] and (i == 0 or not alive[i - 1]):
            nxt = i
        respawn_at[i] = nxt

    fig = plt.figure(figsize=(10, 5.2))
    gs = fig.add_gridspec(3, 2, width_ratios=[1, 1.35], height_ratios=[1.3, 1, 1])
    ax_g = fig.add_subplot(gs[:, 0])
    ax_z = fig.add_subplot(gs[0, 1])
    ax_zb = fig.add_subplot(gs[1, 1])
    ax_b = fig.add_subplot(gs[2, 1])

    im = ax_g.imshow(g[0], cmap=CMAP, vmin=0, vmax=5)
    ax_g.set_xticks([]); ax_g.set_yticks([])
    title = ax_g.set_title('', fontsize=10)
    event = ax_g.text(0.5, -0.03, '', transform=ax_g.transAxes, ha='center', va='top',
                      fontsize=13, fontweight='bold')
    ax_g.text(0.5, -0.15, 'blue agent · green food · red hazard · grey wall',
              transform=ax_g.transAxes, ha='center', fontsize=8, color='#444')

    W = 80
    lines = [ax_z.plot([], [], lw=1.4, label=f'z[{d}]')[0] for d in range(z.shape[1])]
    cursor = ax_z.axvline(0, color='k', lw=0.6)
    ax_z.set_ylim(-1.05, 1.05)
    ax_z.set_ylabel('affect z', fontsize=8)
    ax_z.legend(fontsize=6, ncol=4, loc='upper left')
    ax_z.set_title('emergent affect (learned, never hand-designed)', fontsize=9)

    bars = ax_zb.bar(range(z.shape[1]), z[0], color=[f'C{d}' for d in range(z.shape[1])])
    ax_zb.set_ylim(-1.05, 1.05); ax_zb.axhline(0, color='k', lw=0.5)
    ax_zb.set_xticks(range(z.shape[1])); ax_zb.set_xticklabels([f'z[{d}]' for d in range(z.shape[1])], fontsize=7)
    ax_zb.set_ylabel('now', fontsize=8)

    labels = ['energy'] + [f'damage {s}' for s in SIDES]
    hb = ax_b.barh(range(5), [energy[0]] + list(dmg[0]),
                   color=['#3aa655'] + ['#d7263d'] * 4)
    ax_b.set_xlim(0, 1); ax_b.set_yticks(range(5)); ax_b.set_yticklabels(labels, fontsize=7)
    ax_b.invert_yaxis()
    ax_b.set_title('body (interoception)', fontsize=8)
    fig.tight_layout()

    hold = {'txt': '', 'left': 0}

    def step(i):
        src = last_live[i]
        im.set_data(g[src]); im.set_alpha(1.0 if alive[i] else 0.3)
        regime = f"{'poor' if k_nut[i] else 'normal'} food, {'fragile' if k_frag[i] else 'normal'} body"
        title.set_text(f'step {i} · action {ACTIONS[acts[i]] if acts[i] < 5 else acts[i]}\n'
                       f'hidden regime: {regime}')
        if not alive[i]:
            left = respawn_at[i] - i if respawn_at[i] >= 0 else None
            hold.update(txt='DEAD' + (f' — respawn in {left} steps' if left else ''), left=1, c='k')
        elif terminal[i]:
            hold.update(txt='DIED', left=3, c='k')
        elif i > 0 and not alive[i - 1]:
            hold.update(txt='REBORN (new body, new layout)', left=4, c='#1d4ed8')
        elif contact[i]:
            hold.update(txt='HURT (hazard)', left=4, c='#d7263d')
        elif ate[i]:
            hold.update(txt='ATE', left=4, c='#3aa655')
        if hold['left'] > 0:
            event.set_text(hold['txt']); event.set_color(hold['c']); hold['left'] -= 1
        else:
            event.set_text('')
        lo = max(0, i - W)
        for d, ln in enumerate(lines):
            ln.set_data(range(lo, i + 1), z[lo:i + 1, d])
        ax_z.set_xlim(lo, lo + W)
        cursor.set_xdata([i, i])
        for d, b in enumerate(bars):
            b.set_height(z[i, d])
        for j, b in enumerate(hb):
            b.set_width(energy[src] if j == 0 else dmg[src, j - 1])
        return [im, title, event, cursor, *lines, *bars, *hb]

    anim = animation.FuncAnimation(fig, step, frames=frames, interval=1000 / fps, blit=False)
    os.makedirs(out, exist_ok=True)
    stem = os.path.join(out, f'rollout_env{env}')
    anim.save(stem + '.gif', writer=animation.PillowWriter(fps=fps), dpi=80)
    written = [stem + '.gif']
    if shutil.which('ffmpeg'):
        anim.save(stem + '.mp4', writer=animation.FFMpegWriter(fps=fps, bitrate=1800), dpi=110)
        written.append(stem + '.mp4')
    plt.close(fig)
    return written


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--traces', default=DEFAULT_TRACES)
    ap.add_argument('--env', type=int, default=0)
    ap.add_argument('--steps', type=int, default=240)
    ap.add_argument('--fps', type=int, default=8)
    ap.add_argument('--out', default=os.path.join(ROOT, 'figures'))
    a = ap.parse_args()
    for f in render(a.traces, a.env, a.steps, a.out, a.fps):
        print('wrote', f, f'{os.path.getsize(f) / 1e6:.1f} MB')


if __name__ == '__main__':
    main()
