from __future__ import annotations

from .config import Config
from ..datasets import L1Puppi
from ..codecs import ConditionedJetCodec, ConstituentCodec

from dataclasses import dataclass

#-----------------------------------------------------------------------------

@dataclass
class L1PuppiJetConfig(Config):
    dataset = L1Puppi
    codec   = ConditionedJetCodec


@dataclass
class L1PuppiConstituentConfig(Config):
    dataset = L1Puppi
    codec   = ConstituentCodec
