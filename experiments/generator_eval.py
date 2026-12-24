from puppibuff import Generator
from puppibuff.analyses import (axis_delta_r, flatten, pairwise_delta_r,
                                plot_histograms, sliced_wasserstein)
from puppibuff.utils import output_dir

import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
plt.style.use("puppibuff.style")

#-----------------------------------------------------------------------------

# Evaluation of a generator archive from `puppibuff bundle`

N_SAMPLES = 1_000_000                   # Per generated series

OBSERVABLES = { "pairwise_delta_r": pairwise_delta_r,
                "axis_delta_r":     axis_delta_r }


def observables(source):
    """Every `OBSERVABLES` of `source`."""
    return { name: observable(source)
             for name, observable in OBSERVABLES.items() }


def main():
    if len(sys.argv) < 2:
        sys.exit(f"Usage: { sys.argv[0] } <generator>")

    generator = Generator.load(sys.argv[1])
    config, codec, flowbdt = generator.constituent_model

    data = config.dataset()

    held_out   = data[-N_SAMPLES:]      # Training takes the first jets
    conditions = codec.conditions(held_out)
    samples = {
        "Generator":    generator.sample(N_SAMPLES),
        "On training jets": codec.decode(
            flowbdt.sample(len(conditions), conditions = conditions),
            conditions
        ),
    }

    out = output_dir(__file__) / Path(sys.argv[1]).stem
    out.mkdir(exist_ok = True)

    plot_histograms(data, samples).savefig(out / "constituents.pdf")
    plot_histograms(data, samples,      # Only plot jet kinematics
                    channels = generator.jet_model.codec.s_KINEMATICS) \
        .savefig(out / "jets.pdf")

    sample_observables = { label: observables(sample)
                           for label, sample in samples.items() }
    
    plot_histograms(observables(held_out), sample_observables) \
        .savefig(out / "observables.pdf")

    print(f"\nSliced Wasserstein on constituents { codec.s_KINEMATICS }")
    for label, sample in samples.items():
        distance = sliced_wasserstein(flatten(data), flatten(sample),
                                      channels = codec.s_KINEMATICS)
        print(f"  { label :<18}{ distance :.4f}")

    print(f"\nWrote plots to { out }.")


if __name__ == "__main__":
    main()
