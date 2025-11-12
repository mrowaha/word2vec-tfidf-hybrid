from typing import List, Literal

import pandas as pd
import spacy
from spacy.language import Language
from spacy.tokens import Doc, Token

def make_nlp(*, remove_stopwords: bool = True, parse_numbers: Literal["replace", "remove"] = "replace", custom_stop_words: list[str] = []) -> Language:
    nlp = spacy.blank("en")
    for custom_stop_word in custom_stop_words:
        nlp.Defaults.stop_words.add(custom_stop_word)

    if remove_stopwords:
        @Language.component("remove_stopwords")
        def remove_stopwords_component(doc: Doc) -> Doc:
            filtered = [t for t in doc if not t.is_stop]
            doc.user_data["no_stop_tokens"] = [t.text for t in filtered]
            return Doc(doc.vocab, words=[t.text for t in filtered])

        nlp.add_pipe("remove_stopwords")

    if parse_numbers == "replace":
        @Language.component("add_number_placeholder")
        def add_number_placeholder_component(doc: Doc) -> Doc:
            mapped = ["<num>" if t.like_num else t.text for t in doc]
            return Doc(doc.vocab, words=mapped)
        nlp.add_pipe("add_number_placeholder")
    else:
        @Language.component("remove_numbers")
        def remove_numbers_component(doc: Doc) -> Doc:
            filtered = [t for t in doc if not t.like_num]
            return Doc(doc.vocab, words=[t.text for t in filtered])
        nlp.add_pipe("remove_numbers")

    @Language.component("normalize_token")
    def normalize_token(doc: Doc) -> Doc:
        normalized_tokens: List[str] = []
        i = 0
        N = len(doc)

        while i < N:
            tok = doc[i]

            # Skip punctuation
            if tok.is_punct:
                i += 1
                continue

            # Handle A & B pattern → ["a", "b"]
            if (
                tok.is_alpha
                and i + 2 < N
                and doc[i + 1].text == "&"
                and doc[i + 2].is_alpha
            ):
                left = tok.lower_
                right = doc[i + 2].lower_
                normalized_tokens.append(left)
                normalized_tokens.append(right)
                i += 3
                continue

            # Lowercase + remove apostrophes
            txt = tok.lower_.replace("'", "")
            if any(ch.isalpha() for ch in txt):
                normalized_tokens.append(txt)

            i += 1

        doc.user_data["normalized_tokens"] = normalized_tokens
        return doc

    nlp.add_pipe("normalize_token", last=True)
    return nlp


def preprocess_text(*, nlp: Language, text: str) -> List[str]:
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return []

    doc = nlp(text)
    return doc.user_data.get("normalized_tokens", [])
