from __future__ import annotations

from .config import Config
from ..datasets import ToyJet, ToyPuppi
from ..codecs import ConstituentCodec, UnconditionalJetCodec, JetCodec

from dataclasses import dataclass

#-----------------------------------------------------------------------------

@dataclass
class ToyJetConfig(Config):
    dataset = ToyJet
    codec   = UnconditionalJetCodec


@dataclass
class ToyPuppiJetConfig(Config):
    dataset = ToyPuppi
    codec   = JetCodec


@dataclass
class ToyPuppiConstituentConfig(Config):
    dataset = ToyPuppi
    codec   = ConstituentCodec
