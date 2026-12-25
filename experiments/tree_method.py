from puppibuff.configs import PuppiJetConfig
from puppibuff.utils import output_dir

import json
import resource
import sys
import time
import numpy as np
import matplotlib.pyplot as plt
plt.style.use("puppibuff.style")

#-----------------------------------------------------------------------------

# Benchmark of XGBoost's tree methods. `exact` against `hist` at several `max_bin`. 
# With the default 256 bins, `hist` leaves a dip near 60 GeV and an empty tail.
#
# One run per call, so each can be its own batch job as
#   uv run tree_method.py <method> [n_events | all] [seed]
#   uv run tree_method.py summary
# with <method> is a key of METHODS. Results go to output/tree_method/.
#
# `linspace*` use `FlowBDT`'s evenly spaced bins (`Config.linspace_bins`),
# `hist*` use plain quantile (frequency) bins.
METHODS: dict[str, dict] = {
    "exact":       { "tree_config": { "tree_method": "exact" } },
    "hist256":     { "tree_config": { "max_bin": 256 },   "linspace_bins": False },
    "hist1k":      { "tree_config": { "max_bin": 1024 },  "linspace_bins": False },
    "hist4k":      { "tree_config": { "max_bin": 4096 },  "linspace_bins": False },
    "hist16k":     { "tree_config": { "max_bin": 16384 }, "linspace_bins": False },
    "hist64k":     { "tree_config": { "max_bin": 65536 }, "linspace_bins": False },
    "linspace256": { "tree_config": { "max_bin": 256 },   "linspace_bins": True },
    "linspace1k":  { "tree_config": { "max_bin": 1024 },  "linspace_bins": True },
}

N_SAMPLES = 29_000_000                  # Same as training dataset
PT_CUTS   = [ 60, 100, 150, 200 ]       # GeV, tail population above these

#-----------------------------------------------------------------------------

def run(method: str, n_events: int | None, seed: int) -> None:
    config = PuppiJetConfig(n_events = n_events, seed = seed,
                            **METHODS[method])

    data, codec, flowbdt, x, y = config.setup()

    start = time.perf_counter()
    flowbdt.fit(x, y)
    fit_time = time.perf_counter() - start

    start = time.perf_counter()
    samples = codec.decode(flowbdt.sample(N_SAMPLES))
    sample_time = time.perf_counter() - start
                                        # Compare to unseen jets if any
    holdout = data[n_events:]

    results = {
        "method":     method, 
        "n_events":   n_events, 
        "seed":       seed,
        "fit_s":      fit_time, 
        "sample_s":   sample_time,
        "max_rss_gb": max_rss_gb(),     # NB: includes sampling, not only the fit
        "tail": { cut: float( (samples["pt"] > cut).mean() ) for cut in PT_CUTS },
        "tail_data": { cut: float( (holdout["pt"] > cut).mean() )
                       for cut in PT_CUTS },
    }

    name = run_name(method, n_events, seed)
    outdir = output_dir(__file__)
    (outdir / f"{ name }.json").write_text(json.dumps(results, indent = 1))
                                        # For the pt plot in `summary`
    np.save(outdir / f"{ name }_pt.npy", samples["pt"])

    print(json.dumps(results, indent = 1))


def max_rss_gb() -> float:
    """Peak memory usage of this process."""
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                                        # Linux reports kB, macOS bytes
    return rss / (2**30 if sys.platform == "darwin" else 2**20)


def run_name(method: str, n_events: int | None, seed: int) -> str:
    return f"{ method }_ne{ n_events or 'all' }_s{ seed }"

#--- Summary ---

def summary() -> None:
    """Table of every saved run, mean ± std over seeds, and plots of pt
    and cost."""
    outdir  = output_dir(__file__)
    results = [ json.loads(path.read_text())
                for path in sorted(outdir.glob("*.json")) ]

    groups: dict[tuple, list[dict]] = {}
    for result in results:              # Group together different seeds
        key = ( result["method"], result["n_events"] )
        groups.setdefault(key, []).append(result)

    cuts = list(results[0]["tail"])     # JSON turned the int cuts into str keys
    head = (f"{ 'method' :>11} { 'events' :>8} { 'seeds' :>5} { 'fit/s' :>8} "
            f"{ 'GB' :>5} " + " ".join(f"{ '>' + cut :>13}" for cut in cuts))
    lines = [ head ]

                                        # str: None won't sort with ints
    for (method, n_events), runs in sorted(groups.items(), key = str):
        def stat(get) -> str:           # Mean ± std over this group's seeds
            values = np.array([ get(run) for run in runs ])
            return f"{ values.mean() :.4f}±{ values.std() :.4f}"

        tails = " ".join(                 # Generated / data fraction
            f"{ stat(lambda r: r['tail'][c] / r['tail_data'][c]) :>13}"
            for c in cuts)

        lines.append(
            f"{ method :>11} { str(n_events or 'all') :>8} { len(runs) :>5} "
                                        # Mean over seeds for fit time
            f"{ np.mean([ r['fit_s'] for r in runs ]) :>8.0f} "
                                        # Worst over seeds for max RSS
            f"{ max(run['max_rss_gb'] for run in runs) :>5.1f} " + tails
        )

    table = "\n".join(lines) + "\n(tail: generated / data fraction)"
    
    print(table)
    (outdir / "summary.txt").write_text(table + "\n")

    plot_pt(outdir, groups)


                                        # Increasing bin size with pT so the 
                                        # sparse tail is smooth without blurring 
                                        # the 60 GeV dip
PT_EDGES = [ 0., *np.unique(np.round(np.geomspace(1, 300, 100))) ]

def plot_pt(outdir, groups) -> None:
    """pT curves pooled over seeds"""
    data  = PuppiJetConfig.dataset()

    for n_events in { key[1] for key in groups }:
        figure, axis = plt.subplots()
        holdout = data[n_events:]
        axis.hist(holdout["pt"], PT_EDGES, density = True, color = ".8",
                  label = "Target")

        for method in METHODS:
            runs = groups.get((method, n_events))
            if runs is None:
                continue

            paths = [ outdir / f"{ run_name(method, n_events, run['seed']) }_pt.npy"
                      for run in runs ]
            pt = np.concatenate([ np.load(path) for path in paths ])
            axis.hist(pt, PT_EDGES, density = True, histtype = "step",
                      label = method)

        axis.set(yscale = "log", xlabel = r"$p_\mathrm{T}$ / GeV", ylabel = "Density")
        axis.legend()
        figure.savefig(outdir / f"pt_ne{ n_events or 'all' }.pdf")
        plt.close(figure)


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in [ *METHODS, "summary" ]:
        sys.exit(f"Usage: { sys.argv[0] } <{ '|'.join(METHODS) }|summary> "
                 f"[n_events | all] [seed]")

    if sys.argv[1] == "summary":
        return summary()
                                        # PuppiJetConfig's default
    events   = sys.argv[2] if len(sys.argv) > 2 else "500_000"
    n_events = None if events == "all" else int(events)
    seed     = int(sys.argv[3]) if len(sys.argv) > 3 else 0

    run(sys.argv[1], n_events, seed)


if __name__ == "__main__":
    main()
