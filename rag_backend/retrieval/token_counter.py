
from functools import lru_cache

import sentencepiece as spm

from huggingface_hub import hf_hub_download


MODEL_NAME = "yandex/YandexGPT-5-Lite-8B-instruct"

DEFAULT_CONTEXT_BUDGET = 2700


@lru_cache(maxsize=1)
def get_tokenizer():
    model_path = hf_hub_download(
        repo_id=MODEL_NAME,
        filename="original_tokenizer/tokenizer.model"
    )

    return spm.SentencePieceProcessor(
        model_file=model_path
    )


def count_tokens(text):
    tokenizer = get_tokenizer()

    return len(
        tokenizer.encode(
            text,
            out_type=int
        )
    )
