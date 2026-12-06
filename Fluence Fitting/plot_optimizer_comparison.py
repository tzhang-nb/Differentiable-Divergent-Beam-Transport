"""Plot the primary four-beam optimizer objective histories on one figure."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'results' / 'Constant Fluence Map_4 Beam'
RUNS = (
    ('FISTA', 'FISTA', '#087F83'),
    ('SGD', 'SGD no momentum lr0.1 iter100 bev128', '#E07A2D'),
    ('SGD + momentum', 'SGD momentum0.9 lr0.1 iter100 bev128', '#506DAA'),
)


def main():
    fig, ax = plt.subplots(figsize=(8.4, 5.2), constrained_layout=True)
    for label, folder, color in RUNS:
        run_dir = RESULTS / folder
        settings = json.loads((run_dir / 'settings_and_summary.json').read_text())
        if settings['alpha_target'] != 3.0 or settings['alpha_non_target'] != 1.0:
            raise ValueError(f'{folder} does not use alpha_T=3 and alpha_N=1')
        with (run_dir / 'optimization_history.csv').open(newline='') as stream:
            rows = list(csv.DictReader(stream))
        iterations = [int(row['iteration']) for row in rows]
        objective = [float(row['objective']) for row in rows]
        ax.plot(iterations, objective, label=label, color=color, linewidth=2.3)

    ax.set_title(r'Four-beam fluence fitting ($\alpha_T=3$, $\alpha_N=1$)')
    ax.set_xlabel('Iteration')
    ax.set_ylabel(r'Objective function $F(f)$')
    ax.grid(True, alpha=0.28)
    ax.legend(frameon=True)
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    out = RESULTS / 'FISTA' / 'optimizer_convergence_comparison.png'
    fig.savefig(out, dpi=280)
    plt.close(fig)
    print(out)


if __name__ == '__main__':
    main()
