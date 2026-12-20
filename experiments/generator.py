from puppibuff import Generator
from puppibuff.analyses import plot_histograms
from puppibuff.configs import L1PuppiConstituentConfig, L1PuppiJetConfig
from puppibuff.utils import output_dir

import matplotlib.pyplot as plt
plt.style.use("puppibuff.style")

#-----------------------------------------------------------------------------

# Two-stage generator: a jet model (jet pt, eta, phi | multiplicity) and a
# constituent model (constituents in the jet frame | multiplicity, jet pt, eta,
# phi), trained separately on the same data and chained by `Generator`. The
# constituent model on the data's jets is plotted too.

JET_CONFIG         = L1PuppiJetConfig
CONSTITUENT_CONFIG = L1PuppiConstituentConfig

N_SAMPLES = 500_000

JET_CHANNELS = [ "jet_pt", "jet_eta", "jet_phi" ]

def train(Config, data):
    config = Config()
    _, codec, flowbdt, x, y = config.setup(data)

    flowbdt.fit(x, y)

    return config, codec, flowbdt


def main():
    data = JET_CONFIG.dataset()         # Loaded once for both stages

    jet_model         = train(JET_CONFIG, data)
    constituent_model = train(CONSTITUENT_CONFIG, data)

    out = output_dir(__file__)
    generator = Generator(jet_model, constituent_model)
    generator.save(str(out / "generator"))

    _, codec, flowbdt = constituent_model
    conditions   = codec.conditions(data[:N_SAMPLES])
    on_data_jets = flowbdt.sample(N_SAMPLES, conditions = conditions)

    samples = {
        "Generator": generator.sample(N_SAMPLES),
        "Conditioned on training jets": codec.decode(on_data_jets, conditions),
    }

    plot_histograms(data, samples).savefig(out / "constituents.pdf")
    plot_histograms(data, samples, channels = JET_CHANNELS).savefig(out / "jets.pdf")


if __name__ == "__main__":
    main()
