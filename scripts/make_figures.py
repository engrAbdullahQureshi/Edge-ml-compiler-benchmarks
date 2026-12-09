import json, pathlib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

LOGS = pathlib.Path('/home/user/edge-bench/results/bench-llamacpp/benchmarks/logs')
OUT = pathlib.Path('/home/user/edge-bench/results archive/figures')
OUT.mkdir(parents=True, exist_ok=True)

BLUE, ORANGE, AQUA = '#257de0', '#f47230', '#00b894'
INK, MUTED, GRID = '#1a1a1a', '#5a5a5a', '#d8d8d8'

plt.rcParams.update({
    'figure.dpi': 160, 'savefig.dpi': 160, 'font.size': 9,
    'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'text.color': INK,
    'xtick.color': MUTED, 'ytick.color': MUTED,
    'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6,
    'axes.spines.top': False, 'axes.spines.right': False,
    'savefig.bbox': 'tight', 'figure.facecolor': 'white',
})

t8 = json.load(open(LOGS / 't8_1_table.json'))
bench = json.load(open(LOGS / 't7_2_llama_bench_parsed.json'))
roof = json.load(open(LOGS / 't7_3_roofline.json'))

ORDER = ['F16', 'Q8_0', 'Q6_K', 'Q4_K_M', 'Q3_K_M', 'Q2_K']


def tps(model, fmt, test, threads):
    for r in bench.get(model, {}).get(fmt, []):
        if r['test'].startswith(test) and r['threads'] == threads:
            return r['tps_mean']
    return None


# ---------- Figure 1: step 7.2 predicted vs measured decode ----------
cfgs = [(k, v) for k, v in roof.items() if v.get('predicted_tps')]
fig, ax = plt.subplots(figsize=(5.0, 3.2))
x = range(len(cfgs))
w = 0.38
ax.bar([i - w / 2 for i in x], [v['predicted_tps'] for _, v in cfgs], w,
       color=BLUE, label='Predicted (bandwidth bound)', zorder=3)
ax.bar([i + w / 2 for i in x], [v['measured_tps'] for _, v in cfgs], w,
       color=ORANGE, label='Measured (llama-bench)', zorder=3,
       yerr=[v['std'] for _, v in cfgs], capsize=3, ecolor=MUTED)
for i, (_, v) in enumerate(cfgs):
    ax.text(i - w / 2, v['predicted_tps'] + 0.25, f"{v['predicted_tps']:.1f}",
            ha='center', fontsize=8, color=INK)
    ax.text(i + w / 2, v['measured_tps'] + 0.4, f"{v['measured_tps']:.1f}",
            ha='center', fontsize=8, color=INK)
ax.set_xticks(list(x))
ax.set_xticklabels([k.replace('_', ' ').replace('Q4 K M', 'Q4_K_M') for k, _ in cfgs])
ax.set_ylabel('Decode throughput (tokens/s)')
ax.set_xlabel('Qwen2.5-1.5B-Instruct configuration')
ax.set_title('Predicted vs measured decode speed', loc='left', fontsize=10)
ax.legend(frameon=False, fontsize=8)
ax.set_ylim(0, max(v['measured_tps'] for _, v in cfgs) * 1.3)
fig.savefig(OUT / 't7_2_predicted_vs_measured.png')
plt.close(fig)

# ---------- Figure 2: throughput vs bits per weight ----------
n_qwen = t8['F16']['size_mb'] * 1e6 / 2.0        # F16 => 2 bytes/weight
n_gpt2 = 124_439_808
gpt2_mb = {'F16': 248.0, 'Q8_0': 136.7, 'Q4_0': 84.8}

fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.3))
for ax, (model, n_par, sizes, fmts) in zip(axes, [
        ('qwen', n_qwen, {f: t8[f]['size_mb'] for f in t8}, ['Q8_0', 'Q4_K_M', 'Q2_K']),
        ('gpt2', n_gpt2, gpt2_mb, ['F16', 'Q8_0', 'Q4_0'])]):
    pts = []
    for f in fmts:
        if f not in sizes:
            continue
        bpw = sizes[f] * 1e6 * 8 / n_par
        pts.append((bpw, f, tps(model, f, 'pp', 2), tps(model, f, 'tg', 2)))
    pts.sort()
    bp = [p[0] for p in pts]
    ax.plot(bp, [p[2] for p in pts], 'o-', color=BLUE, lw=2, ms=7,
            label='Prefill (pp512)', zorder=3)
    ax.plot(bp, [p[3] for p in pts], 's-', color=ORANGE, lw=2, ms=7,
            label='Decode (tg128)', zorder=3)
    for b, f, pp, tg in pts:
        ax.annotate(f, (b, tg), textcoords='offset points', xytext=(0, -16),
                    ha='center', fontsize=7.5, color=MUTED, annotation_clip=False)
    ax.set_xlabel('Effective bits per weight')
    ax.set_ylabel('Throughput (tokens/s)')
    ax.set_yscale('log')
    ax.margins(x=0.18)
    lo = min(p[3] for p in pts)
    hi = max(p[2] for p in pts)
    ax.set_ylim(lo * 0.70, hi * 1.35)
    ax.set_title({'qwen': 'Qwen2.5-1.5B-Instruct', 'gpt2': 'GPT-2 small'}[model],
                 loc='left', fontsize=10)
    ax.legend(frameon=False, fontsize=8)
fig.suptitle('Prefill and decode throughput vs bits per weight (2 threads)',
             fontsize=10, x=0.02, ha='left')
fig.tight_layout(rect=[0, 0, 1, 0.94])
fig.savefig(OUT / 't7_2_throughput_vs_bpw.png')
plt.close(fig)

# ---------- Figure 3: step 8.1 perplexity vs file size ----------
fig, ax = plt.subplots(figsize=(5.4, 3.4))
fmts = [f for f in ORDER if f in t8]
xs = [t8[f]['size_mb'] for f in fmts]
ys = [t8[f]['ppl'] for f in fmts]
ax.plot(xs, ys, '-', color=GRID, lw=1.5, zorder=1)
ax.scatter(xs, ys, s=70, color=BLUE, zorder=3, edgecolor='white', linewidth=1.5)
for f, x_, y_ in zip(fmts, xs, ys):
    ax.annotate(f'{f}\n{y_:.2f}', (x_, y_), textcoords='offset points',
                xytext=(6, 8), fontsize=7.5, color=INK)
ax.set_xlabel('Model file size (MB)')
ax.set_ylabel('WikiText-2 perplexity (lower is better)')
ax.set_title('Perplexity vs file size — all points Pareto-optimal; knee at Q4_K_M',
             loc='left', fontsize=9.5)
ax.set_ylim(min(ys) * 0.93, max(ys) * 1.12)
fig.savefig(OUT / 't8_1_ppl_vs_size.png')
plt.close(fig)

# ---------- Figure 4: step 8.1 perplexity vs decode speed ----------
have = [f for f in ORDER if f in t8 and t8[f].get('decode_tps_2t')]
fig, ax = plt.subplots(figsize=(5.4, 3.4))
xs = [t8[f]['decode_tps_2t'] for f in have]
ys = [t8[f]['ppl'] for f in have]
ax.scatter(xs, ys, s=70, color=AQUA, zorder=3, edgecolor='white', linewidth=1.5)
for f, x_, y_ in zip(have, xs, ys):
    ax.annotate(f'{f}\n{y_:.2f} @ {x_:.1f} tok/s', (x_, y_),
                textcoords='offset points', xytext=(-8, 10), fontsize=7.5, color=INK)
ax.set_xlabel('Decode throughput, 2 threads (tokens/s)')
ax.set_ylabel('WikiText-2 perplexity (lower is better)')
ax.set_title('Perplexity vs decode speed (formats with measured throughput)',
             loc='left', fontsize=9.5)
ax.set_xlim(min(xs) - 1.5, max(xs) + 2.0)
ax.set_ylim(min(ys) * 0.9, max(ys) * 1.15)
fig.savefig(OUT / 't8_1_ppl_vs_speed.png')
plt.close(fig)

print('figures written:')
for p in sorted(OUT.glob('t*.png')):
    print(' ', p.name, f'{p.stat().st_size/1024:.0f} KB')
