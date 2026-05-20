"""Property-based tests for the tokenizers library using Hypothesis."""
import pickle

import pytest
from hypothesis import given, settings, example
from hypothesis import strategies as st

from tokenizers import AddedToken, Encoding, NormalizedString, Tokenizer
from tokenizers.models import BPE, WordLevel
from tokenizers.normalizers import (
    Lowercase,
    NFC,
    NFKC,
    NFD,
    NFKD,
    Sequence as NormalizerSequence,
    Strip,
    StripAccents,
)
from tokenizers.pre_tokenizers import Whitespace


# ---------------------------------------------------------------------------
# Shared strategies
# ---------------------------------------------------------------------------

# Printable text without surrogates — realistic tokenizer input
printable_text = st.text(
    alphabet=st.characters(
        blacklist_categories=("Cs",),  # exclude surrogates
        blacklist_characters="\x00",
    ),
    max_size=200,
)

# Small vocabulary of simple tokens for building a WordLevel tokenizer
_VOCAB_TOKENS = ["hello", "world", "foo", "bar", "baz", "the", "a", "is", "test", "[UNK]"]
_VOCAB = {tok: i for i, tok in enumerate(_VOCAB_TOKENS)}


def _make_wordlevel_tokenizer() -> Tokenizer:
    """Return a minimal WordLevel tokenizer with a fixed vocabulary."""
    tokenizer = Tokenizer(WordLevel(vocab=_VOCAB, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    return tokenizer


def _make_bpe_tokenizer() -> Tokenizer:
    """Return a minimal BPE tokenizer with a handful of added tokens."""
    tokenizer = Tokenizer(BPE())
    tokenizer.add_tokens([AddedToken(t) for t in _VOCAB_TOKENS])
    return tokenizer


# ---------------------------------------------------------------------------
# 1. JSON serialization roundtrip
# ---------------------------------------------------------------------------


class TestTokenizerSerializationRoundtrip:
    """Tokenizer.to_str / from_str must be a lossless roundtrip."""

    def _assert_roundtrip(self, tokenizer: Tokenizer) -> None:
        json_str = tokenizer.to_str()
        restored = Tokenizer.from_str(json_str)
        # Re-serializing the restored tokenizer must produce identical JSON
        assert restored.to_str() == json_str

    def test_roundtrip_empty_bpe(self):
        self._assert_roundtrip(Tokenizer(BPE()))

    def test_roundtrip_wordlevel(self):
        self._assert_roundtrip(_make_wordlevel_tokenizer())

    def test_roundtrip_bpe_with_added_tokens(self):
        self._assert_roundtrip(_make_bpe_tokenizer())

    def test_roundtrip_with_normalizer(self):
        tokenizer = _make_wordlevel_tokenizer()
        tokenizer.normalizer = NormalizerSequence([Lowercase(), Strip()])
        self._assert_roundtrip(tokenizer)

    @given(
        added=st.lists(
            st.text(alphabet=st.characters(blacklist_categories=("Cs",)), min_size=1, max_size=20),
            min_size=0,
            max_size=10,
            unique=True,
        )
    )
    @settings(max_examples=50)
    def test_roundtrip_with_arbitrary_added_tokens(self, added: list[str]):
        """Adding arbitrary tokens and serializing must roundtrip cleanly."""
        tokenizer = Tokenizer(BPE())
        tokenizer.add_tokens([AddedToken(t) for t in added])
        self._assert_roundtrip(tokenizer)


# ---------------------------------------------------------------------------
# 2. Pickle roundtrip for component objects
# ---------------------------------------------------------------------------


class TestPickleRoundtrip:
    """All public component objects must survive a pickle roundtrip."""

    @given(
        content=st.text(
            alphabet=st.characters(blacklist_categories=("Cs",)), min_size=1, max_size=50
        ),
        lstrip=st.booleans(),
        rstrip=st.booleans(),
        single_word=st.booleans(),
        normalized=st.booleans(),
        special=st.booleans(),
    )
    @settings(max_examples=50)
    def test_added_token_pickle(
        self,
        content: str,
        lstrip: bool,
        rstrip: bool,
        single_word: bool,
        normalized: bool,
        special: bool,
    ):
        """AddedToken must survive pickle with all field values preserved."""
        token = AddedToken(
            content,
            lstrip=lstrip,
            rstrip=rstrip,
            single_word=single_word,
            normalized=normalized,
            special=special,
        )
        restored: AddedToken = pickle.loads(pickle.dumps(token))
        assert restored.content == token.content
        assert restored.lstrip == token.lstrip
        assert restored.rstrip == token.rstrip
        assert restored.single_word == token.single_word
        assert restored.normalized == token.normalized
        assert restored.special == token.special

    def test_tokenizer_pickle(self):
        """Tokenizer must survive pickle and re-serialize identically."""
        tokenizer = _make_wordlevel_tokenizer()
        restored: Tokenizer = pickle.loads(pickle.dumps(tokenizer))
        assert restored.to_str() == tokenizer.to_str()

    def test_normalizer_sequence_pickle(self):
        norm = NormalizerSequence([Lowercase(), Strip()])
        restored = pickle.loads(pickle.dumps(norm))
        assert type(restored) == type(norm)


# ---------------------------------------------------------------------------
# 3. Normalizer idempotence
# ---------------------------------------------------------------------------


class TestNormalizerIdempotence:
    """Applying a normalizer twice must equal applying it once."""

    @given(s=printable_text)
    @example(s="")
    @example(s="  Hello World  ")
    @example(s="\t\n  ")
    @settings(max_examples=200)
    def test_lowercase_idempotent(self, s: str):
        norm = Lowercase()
        once = norm.normalize_str(s)
        twice = norm.normalize_str(once)
        assert once == twice

    @given(s=printable_text)
    @example(s="")
    @example(s="   leading and trailing   ")
    @settings(max_examples=200)
    def test_strip_idempotent(self, s: str):
        norm = Strip()
        once = norm.normalize_str(s)
        twice = norm.normalize_str(once)
        assert once == twice

    @given(s=printable_text)
    @example(s="")
    @example(s="café")
    @example(s="é")  # é as precomposed
    @settings(max_examples=200)
    def test_nfc_idempotent(self, s: str):
        norm = NFC()
        once = norm.normalize_str(s)
        twice = norm.normalize_str(once)
        assert once == twice

    @given(s=printable_text)
    @example(s="")
    @example(s="café")
    @settings(max_examples=200)
    def test_nfkc_idempotent(self, s: str):
        norm = NFKC()
        once = norm.normalize_str(s)
        twice = norm.normalize_str(once)
        assert once == twice

    @given(s=printable_text)
    @example(s="")
    @settings(max_examples=200)
    def test_nfd_idempotent(self, s: str):
        norm = NFD()
        once = norm.normalize_str(s)
        twice = norm.normalize_str(once)
        assert once == twice

    @given(s=printable_text)
    @example(s="")
    @settings(max_examples=200)
    def test_nfkd_idempotent(self, s: str):
        norm = NFKD()
        once = norm.normalize_str(s)
        twice = norm.normalize_str(once)
        assert once == twice

    @given(s=printable_text)
    @example(s="")
    @example(s="  HÉLLO  ")
    @settings(max_examples=200)
    def test_sequence_lowercase_strip_idempotent(self, s: str):
        """A Sequence of idempotent normalizers is itself idempotent."""
        norm = NormalizerSequence([Lowercase(), Strip()])
        once = norm.normalize_str(s)
        twice = norm.normalize_str(once)
        assert once == twice


# ---------------------------------------------------------------------------
# 4. Encoding structural invariants
# ---------------------------------------------------------------------------


class TestEncodingInvariants:
    """Encoding fields must be consistent with each other."""

    @given(text=printable_text)
    @example(text="")
    @example(text="hello world")
    @example(text="hello world foo bar")
    @settings(max_examples=200)
    def test_encoding_field_lengths_consistent(self, text: str):
        """ids, tokens, offsets, attention_mask, type_ids must all have the same length."""
        tokenizer = _make_wordlevel_tokenizer()
        enc = tokenizer.encode(text)
        n = len(enc.ids)
        assert len(enc.tokens) == n
        assert len(enc.offsets) == n
        assert len(enc.attention_mask) == n
        assert len(enc.type_ids) == n
        assert len(enc.special_tokens_mask) == n

    @given(text=printable_text)
    @example(text="")
    @example(text="hello world")
    @settings(max_examples=200)
    def test_attention_mask_binary(self, text: str):
        """Every attention_mask value must be 0 or 1."""
        tokenizer = _make_wordlevel_tokenizer()
        enc = tokenizer.encode(text)
        assert all(v in (0, 1) for v in enc.attention_mask)

    @given(text=printable_text)
    @example(text="")
    @example(text="hello world")
    @settings(max_examples=200)
    def test_offsets_within_input_bounds(self, text: str):
        """Every (start, end) offset must be within [0, len(text)]."""
        tokenizer = _make_wordlevel_tokenizer()
        enc = tokenizer.encode(text)
        for start, end in enc.offsets:
            assert 0 <= start <= len(text)
            assert 0 <= end <= len(text)
            assert start <= end

    @given(text=printable_text)
    @example(text="")
    @example(text="hello world")
    @settings(max_examples=200)
    def test_ids_are_valid_vocab_indices(self, text: str):
        """Every token id must be a non-negative integer within vocab size."""
        tokenizer = _make_wordlevel_tokenizer()
        vocab_size = tokenizer.get_vocab_size()
        enc = tokenizer.encode(text)
        assert all(0 <= id_ < vocab_size for id_ in enc.ids)

    @given(
        texts=st.lists(printable_text, min_size=1, max_size=10),
    )
    @settings(max_examples=100)
    def test_encode_batch_length_matches(self, texts: list[str]):
        """encode_batch must return exactly one Encoding per input."""
        tokenizer = _make_wordlevel_tokenizer()
        encodings = tokenizer.encode_batch(texts)
        assert len(encodings) == len(texts)

    @given(text=printable_text)
    @example(text="")
    @example(text="hello world")
    @settings(max_examples=200)
    def test_encode_pickle_roundtrip(self, text: str):
        """Encoding objects must survive pickle."""
        tokenizer = _make_wordlevel_tokenizer()
        enc = tokenizer.encode(text)
        restored: Encoding = pickle.loads(pickle.dumps(enc))
        assert restored.ids == enc.ids
        assert restored.tokens == enc.tokens
        assert restored.offsets == enc.offsets


# ---------------------------------------------------------------------------
# 5. Encode / decode roundtrip
# ---------------------------------------------------------------------------


class TestEncodeDecodeRoundtrip:
    """For tokens that are in the vocabulary, decode(encode(text).ids) must
    recover the original whitespace-separated tokens."""

    # Generate text composed only of known vocabulary words
    _vocab_words = [t for t in _VOCAB_TOKENS if t != "[UNK]"]
    vocab_sentences = st.lists(
        st.sampled_from(_vocab_words), min_size=0, max_size=20
    ).map(lambda words: " ".join(words))

    @given(text=vocab_sentences)
    @example(text="")
    @example(text="hello world")
    @example(text="foo bar baz")
    @settings(max_examples=200)
    def test_decode_inverts_encode_for_known_vocab(self, text: str):
        """Decoding the ids of an encoded in-vocabulary sentence recovers the text."""
        tokenizer = _make_wordlevel_tokenizer()
        enc = tokenizer.encode(text)
        decoded = tokenizer.decode(enc.ids, skip_special_tokens=False)
        # WordLevel with Whitespace pre-tokenizer joins tokens with spaces
        assert decoded == text

    @given(
        texts=st.lists(
            st.lists(st.sampled_from(_vocab_words), min_size=0, max_size=10).map(
                lambda ws: " ".join(ws)
            ),
            min_size=1,
            max_size=8,
        )
    )
    @settings(max_examples=100)
    def test_decode_batch_inverts_encode_batch(self, texts: list[str]):
        """decode_batch must invert encode_batch for in-vocabulary sentences."""
        tokenizer = _make_wordlevel_tokenizer()
        encodings = tokenizer.encode_batch(texts)
        decoded = tokenizer.decode_batch(
            [enc.ids for enc in encodings], skip_special_tokens=False
        )
        assert decoded == texts

    @given(text=vocab_sentences)
    @example(text="")
    @example(text="hello world")
    @settings(max_examples=200)
    def test_encode_deterministic(self, text: str):
        """Encoding the same text twice must produce identical ids."""
        tokenizer = _make_wordlevel_tokenizer()
        assert tokenizer.encode(text).ids == tokenizer.encode(text).ids


# ---------------------------------------------------------------------------
# 6. NormalizedString invariants
# ---------------------------------------------------------------------------


class TestNormalizedStringInvariants:
    @given(s=printable_text)
    @example(s="")
    @example(s="Hello World")
    @settings(max_examples=200)
    def test_original_preserved(self, s: str):
        """NormalizedString.original must always equal the construction input."""
        ns = NormalizedString(s)
        assert ns.original == s

    @given(s=printable_text)
    @example(s="")
    @example(s="  hello  ")
    @settings(max_examples=200)
    def test_lowercase_does_not_grow(self, s: str):
        """Lowercasing must not increase the length of the normalized string."""
        ns = NormalizedString(s)
        ns.lowercase()
        assert len(ns.normalized) <= len(s)

    @given(s=printable_text)
    @example(s="")
    @example(s="  hello  ")
    @settings(max_examples=200)
    def test_strip_does_not_grow(self, s: str):
        """Stripping must not increase the length of the normalized string."""
        ns = NormalizedString(s)
        original_len = len(ns.normalized)
        ns.lstrip()
        ns.rstrip()
        assert len(ns.normalized) <= original_len
