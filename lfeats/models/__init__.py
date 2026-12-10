# Copyright (c) 2026 Nagoya Institute of Technology
# SPDX-License-Identifier: Apache-2.0

"""The module for audio feature extraction models."""

from .contentvec import ContentVecModel
from .dacvae import DACVAEModel
from .data2vec import Data2VecModel
from .data2vec2 import Data2Vec2Model
from .ecapa_tdnn import EcapaTDNNModel
from .emotion2vec import Emotion2VecModel
from .emotion2vec_plus import Emotion2VecPlusModel
from .higgs_audio import HiggsAudioTokenizerModel
from .hubert import HuBERTModel
from .hubert_ja import HuBERTJaModel
from .manager import ModelManager
from .mimi import MimiModel
from .next_tdnn import NeXtTDNNModel
from .r_spin import RSpinModel
from .r_vector import RVectorModel
from .redimnet import ReDimNetModel
from .redimnet2 import ReDimNet2Model
from .redimnet2_plus import ReDimNet2PlusModel
from .spidr import SpidRModel
from .spin import SpinModel
from .sslzip import SSLZipModel
from .unispeech_sat import UniSpeechSATModel
from .w2v_bert2 import W2VBert2Model
from .wav2vec2 import Wav2Vec2Model
from .wavlm import WavLMModel
from .wavlm_sv import WavLMSVModel
from .whisper import WhisperModel
from .x_codec import XCodecModel
from .x_vector import XVectorModel

MODEL_MAP = {
    "contentvec": ContentVecModel,
    "dacvae": DACVAEModel,
    "data2vec": Data2VecModel,
    "data2vec2": Data2Vec2Model,
    "ecapa-tdnn": EcapaTDNNModel,
    "emotion2vec": Emotion2VecModel,
    "emotion2vec+": Emotion2VecPlusModel,
    "higgs-audio": HiggsAudioTokenizerModel,
    "hubert": HuBERTModel,
    "hubert-ja": HuBERTJaModel,
    "mimi": MimiModel,
    "next-tdnn": NeXtTDNNModel,
    "r-spin": RSpinModel,
    "r-vector": RVectorModel,
    "redimnet": ReDimNetModel,
    "redimnet2": ReDimNet2Model,
    "redimnet2+": ReDimNet2PlusModel,
    "spidr": SpidRModel,
    "spin": SpinModel,
    "sslzip": SSLZipModel,
    "unispeech-sat": UniSpeechSATModel,
    "w2v-bert2": W2VBert2Model,
    "wav2vec2": Wav2Vec2Model,
    "wavlm": WavLMModel,
    "wavlm-sv": WavLMSVModel,
    "whisper": WhisperModel,
    "x-codec": XCodecModel,
    "x-vector": XVectorModel,
}

__all__ = [
    "MODEL_MAP",
    "ModelManager",
]
