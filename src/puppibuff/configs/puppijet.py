from __future__ import annotations

from .config import Config
from ..datasets import PuppiJet
from ..codecs import UnconditionalJetCodec

from dataclasses import dataclass

#-----------------------------------------------------------------------------

@dataclass
class PuppiJetConfig(Config):
    dataset = PuppiJet
    codec   = UnconditionalJetCodec
