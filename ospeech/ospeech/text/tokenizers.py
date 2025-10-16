from abc import ABC, abstractmethod

from . import symbols
from .normalization import UNICODE_NORM_FORM, collapse_whitespace, intersperse, preprocess_text

# tokenizer registry
_TOKENIZERS = {}


class BaseTokenizer(ABC):
    name: str
    input_symbols: dict[str, int]
    special_symbols: dict[str, int]

    def __init_subclass__(cls, /, **kwargs):
        _TOKENIZERS.setdefault(cls.name, cls)

    @classmethod
    def get_tokenizer_by_name(cls, name):
        try:
            return _TOKENIZERS[name]
        except KeyError:
            raise ValueError(f"Tokenizer `{name}` does not exist.")

    def __init__(
        self,
        add_blank: bool,
        add_bos_eos: bool,
        normalize_text: bool,
    ):
        self.add_blank = add_blank
        self.add_bos_eos = add_bos_eos
        self.normalize_text = normalize_text

    @abstractmethod
    def __call__(
        self, text: str, language: str, *, split_sentences: bool = True
    ) -> tuple[list[int] | list[list[int]], str]:
        """Return input IDs."""

    def preprocess_text(self, text: str, language: str = None) -> str:
        return preprocess_text(text, language, normalize=self.normalize_text)


class IPATokenizer(BaseTokenizer):
    name = "ipa"
    input_symbols = symbols.SYMBOL_TO_ID
    special_symbols = dict(
        pad=symbols.PAD,
        bos=symbols.BOS,
        eos=symbols.EOS,
    )

    def __call__(
        self, text: str, language: str, *, split_sentences: bool = True
    ) -> tuple[list[int] | list[list[int]], str]:
        phonemes, normalized_text = self.phonemize_text(text, language)
        if not split_sentences:
            phonemes = [phoneme for sentence_phonemes in phonemes for phoneme in sentence_phonemes]
            phonemes = list(collapse_whitespace("".join(phonemes)))
            phoneme_ids = symbols.phonemes_to_ids(phonemes)
            if self.add_blank:
                phoneme_ids = intersperse(phoneme_ids, 0)
            if self.add_bos_eos:
                phoneme_ids = [
                    symbols.BOS_ID,
                    *phoneme_ids,
                    symbols.EOS_ID,
                ]
        else:
            phoneme_ids = []
            for sent_ph in phonemes:
                sent_phonemes = list(collapse_whitespace("".join(sent_ph)))
                phids = symbols.phonemes_to_ids(sent_phonemes)
                if self.add_blank:
                    phids = intersperse(phids, 0)
                if self.add_bos_eos:
                    phids = [symbols.BOS_ID, *phids, symbols.EOS_ID]
                phoneme_ids.append(phids)
        return phoneme_ids, normalized_text

    def phonemize_text(self, text: str, language: str) -> str:
        try:
            from piper import PiperVoice
        except ImportError:
            raise ImportError(
                "piper-tts package is needed for the IPA tokenizer.\n"
                "pip install piper-tts"
            )

        # Preprocess
        text = self.preprocess_text(text, language)
        # Phonemize
        try:
            import os
            from pathlib import Path
            from piper.download_voices import download_voice

            import json
            from urllib.request import urlopen

            voices_url = "https://huggingface.co/rhasspy/piper-voices/resolve/main/voices.json?download=true"
            voices_file = Path.home() / ".cache/ospeech/voices.json"
            if not voices_file.exists():
                with urlopen(voices_url) as response:
                    with open(voices_file, "w") as f:
                        f.write(response.read().decode("utf-8"))

            with open(voices_file, "r") as f:
                voices_dict = json.load(f)

            lang_to_model = {}
            for voice, voice_data in voices_dict.items():
                lang_code = voice_data["language"]["code"]
                lang_to_model[lang_code] = voice

            normalized_lang = language.replace("-", "_")
            model_name = lang_to_model.get(normalized_lang)
            if model_name is None:
                # try matching without region
                lang_code_no_region = normalized_lang.split("_")[0]
                for lang_code in lang_to_model:
                    if lang_code.startswith(lang_code_no_region):
                        model_name = lang_to_model[lang_code]
                        break
            if model_name is None:
                print(f"No piper model found for language: {language}")
                return [[symbols.PAD]], text

            model_dir = Path.home() / ".cache/ospeech/models"
            model_dir.mkdir(parents=True, exist_ok=True)
            model_path = model_dir / f"{model_name}.onnx"
            if not model_path.exists():
                print(f"Downloading piper model: {model_name}")
                download_voice(model_name, model_dir)
            voice = PiperVoice.load(str(model_path))
            phonemes = voice.phonemize(text)
        except Exception as e:
            print(f"[ospeech] Failed to load voice model: {e}")
            return [[symbols.PAD]], text
        return phonemes, text
