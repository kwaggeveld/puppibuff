from __future__ import annotations

from puppibuff import Config, Generator, load_model, save_model
from puppibuff.configs import (ToyJetConfig, ToyPuppiConstituentConfig,
                               ToyPuppiJetConfig)
from puppibuff.utils import wrap

import numpy as np
import pytest

from numpy.typing import NDArray
from pathlib import Path

#-----------------------------------------------------------------------------

N_EVENTS = 2_000

CONFIGS = [ ToyJetConfig, ToyPuppiJetConfig, ToyPuppiConstituentConfig ]


def tiny_config(config: type[Config]) -> Config:
    """`config` with a quick-training model for testing."""
    return config(
        n_steps = 2,
        seed = 0,
        tree_config = { "n_estimators": 5, "max_depth": 2 },
    )


def assert_equal(a: dict[str, NDArray], b: dict[str, NDArray]) -> None:
    assert a.keys() == b.keys()

    for channel in a:
        np.testing.assert_array_equal(a[channel], b[channel], channel)


@pytest.mark.parametrize("s1phi", [ False, True ])
@pytest.mark.parametrize("config", CONFIGS)
def test_codec_round_trip(config: type[Config], s1phi: bool) -> None:
    """Decoding encoded data gives the data back."""
    data  = config.dataset()[:N_EVENTS]
    codec = config.codec(s1phi)
    codec.fit(data)

    decoded = codec.decode(codec.encode(data), codec.conditions(data))

    for channel, values in decoded.items():
        error = values - data[channel]
        if channel.endswith("phi"):
            error = wrap(error)

        np.testing.assert_allclose(error, 0, atol = 1e-4, err_msg = channel)


@pytest.mark.parametrize("config", CONFIGS)
def test_model_save_load(config: type[Config], tmp_path: Path) -> None:
    """Loaded model gives same samples as original model."""
    data  = config.dataset()[:N_EVENTS]
    model = tiny_config(config).train(data)

    path = str(tmp_path / "model")
    save_model(path, *model)
    loaded = load_model(path)

    def sample(codec, flowbdt):
        conditions = codec.conditions(data)
        raw = flowbdt.sample(N_EVENTS, rng = np.random.default_rng(0),
                             conditions = conditions)
        return codec.decode(raw, conditions)

    assert loaded.config == model.config
    assert_equal(sample(*loaded[1:]), sample(*model[1:]))


def test_generator_save_load(tmp_path: Path) -> None:
    """Loaded generator gives same samples as original generator."""
    data = ToyPuppiJetConfig.dataset()[:N_EVENTS]
    generator = Generator(
        tiny_config(ToyPuppiJetConfig).train(data),
        tiny_config(ToyPuppiConstituentConfig).train(data)
    )

    path = str(tmp_path / "generator")
    generator.save(path)
    loaded = Generator.load(path)

    assert_equal(
        loaded.sample(N_EVENTS, np.random.default_rng(0)),
        generator.sample(N_EVENTS, np.random.default_rng(0))
    )
