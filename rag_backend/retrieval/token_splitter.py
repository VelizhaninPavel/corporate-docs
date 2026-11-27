
from retrieval.embeddings import get_model
from retrieval.reranker import get_reranker
from retrieval.glossary import expand_text
from retrieval.chunk_optimizer import update_chunk_id
from retrieval.text_preparation import prepare_search_text


OVERLAP_WORDS = 25
RERANK_QUERY_RESERVE = 96


def split_long_chunks(chunks):
    dense_model = get_model()
    dense_tokenizer = dense_model.tokenizer

    reranker = get_reranker()
    rerank_tokenizer = reranker.tokenizer

    def fits(chunk):
        text = prepare_search_text(chunk)

        dense_text = "passage: " + expand_text(text)

        dense_length = len(
            dense_tokenizer.encode(
                dense_text,
                truncation=False,
                verbose=False
            )
        )

        rerank_length = len(
            rerank_tokenizer.encode(
                text,
                add_special_tokens=False,
                truncation=False,
                verbose=False
            )
        )

        return (
            dense_length <= dense_model.max_seq_length
            and rerank_length
            <= reranker.max_length - RERANK_QUERY_RESERVE
        )

    result = []

    for chunk in chunks:
        if fits(chunk):
            result.append(chunk)
            continue

        words = chunk["text"].split()

        start = 0
        part = 1

        while start < len(words):
            left = start + 1
            right = len(words)
            best_end = start

            while left <= right:
                middle = (left + right) // 2

                item = dict(chunk)
                item["text"] = " ".join(
                    words[start:middle]
                )

                if fits(item):
                    best_end = middle
                    left = middle + 1
                else:
                    right = middle - 1

            if best_end == start:
                raise ValueError(
                    f"Не удалось разделить пункт "
                    f"{chunk['point']}"
                )

            item = dict(chunk)

            item["text"] = " ".join(
                words[start:best_end]
            )

            item["part"] = part

            update_chunk_id(item)

            if not fits(item):
                raise ValueError(
                    "Превышение лимита токенов"
                )

            result.append(item)

            if best_end == len(words):
                break

            start = max(
                start + 1,
                best_end - OVERLAP_WORDS
            )

            part += 1

    return result
