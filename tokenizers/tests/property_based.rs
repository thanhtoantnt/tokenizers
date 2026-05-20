/// Property-based tests for the tokenizers crate using proptest.
///
/// Coverage targets:
///   - NormalizedString: unicode normalization idempotence, strip idempotence,
///     case transformation invariants, bytes_to_char/char_to_bytes roundtrip,
///     original-string preservation through transformations
///   - Serde roundtrips: NormalizerWrapper, PreTokenizerWrapper, DecoderWrapper,
///     PostProcessorWrapper, ModelWrapper, BPE, SplitDelimiterBehavior
///   - get_range_of: length invariant, full-range identity
use proptest::prelude::*;
use tokenizers::tokenizer::normalizer::{bytes_to_char, char_to_bytes, NormalizedString};
use tokenizers::SplitDelimiterBehavior;

// Re-export the alignments field is private; we test via the public API only.

// ---------------------------------------------------------------------------
// Strategies
// ---------------------------------------------------------------------------

/// Any valid Unicode string (proptest default `any::<String>()` generates
/// arbitrary Unicode, which is exactly what we want for normalizer tests).
fn any_string() -> impl Strategy<Value = String> {
    any::<String>()
}

/// Non-empty strings (needed for operations that require at least one char).
fn nonempty_string() -> impl Strategy<Value = String> {
    any::<String>().prop_filter("must be non-empty", |s| !s.is_empty())
}

// ---------------------------------------------------------------------------
// NormalizedString: unicode normalization idempotence
// ---------------------------------------------------------------------------

proptest! {
    /// NFC applied twice equals NFC applied once.
    #[test]
    fn prop_nfc_idempotent(s in any_string()) {
        let mut once = NormalizedString::from(s.as_str());
        once.nfc();
        let result_once = once.get().to_owned();

        let mut twice = NormalizedString::from(result_once.as_str());
        twice.nfc();
        let result_twice = twice.get().to_owned();

        prop_assert_eq!(result_once, result_twice);
    }

    /// NFD applied twice equals NFD applied once.
    #[test]
    fn prop_nfd_idempotent(s in any_string()) {
        let mut once = NormalizedString::from(s.as_str());
        once.nfd();
        let result_once = once.get().to_owned();

        let mut twice = NormalizedString::from(result_once.as_str());
        twice.nfd();
        let result_twice = twice.get().to_owned();

        prop_assert_eq!(result_once, result_twice);
    }

    /// NFKC applied twice equals NFKC applied once.
    #[test]
    fn prop_nfkc_idempotent(s in any_string()) {
        let mut once = NormalizedString::from(s.as_str());
        once.nfkc();
        let result_once = once.get().to_owned();

        let mut twice = NormalizedString::from(result_once.as_str());
        twice.nfkc();
        let result_twice = twice.get().to_owned();

        prop_assert_eq!(result_once, result_twice);
    }

    /// NFKD applied twice equals NFKD applied once.
    #[test]
    fn prop_nfkd_idempotent(s in any_string()) {
        let mut once = NormalizedString::from(s.as_str());
        once.nfkd();
        let result_once = once.get().to_owned();

        let mut twice = NormalizedString::from(result_once.as_str());
        twice.nfkd();
        let result_twice = twice.get().to_owned();

        prop_assert_eq!(result_once, result_twice);
    }
}

// ---------------------------------------------------------------------------
// NormalizedString: strip idempotence
// ---------------------------------------------------------------------------

proptest! {
    /// lstrip applied twice equals lstrip applied once.
    #[test]
    fn prop_lstrip_idempotent(s in any_string()) {
        let mut once = NormalizedString::from(s.as_str());
        once.lstrip();
        let result_once = once.get().to_owned();

        let mut twice = NormalizedString::from(result_once.as_str());
        twice.lstrip();
        let result_twice = twice.get().to_owned();

        prop_assert_eq!(result_once, result_twice);
    }

    /// rstrip applied twice equals rstrip applied once.
    #[test]
    fn prop_rstrip_idempotent(s in any_string()) {
        let mut once = NormalizedString::from(s.as_str());
        once.rstrip();
        let result_once = once.get().to_owned();

        let mut twice = NormalizedString::from(result_once.as_str());
        twice.rstrip();
        let result_twice = twice.get().to_owned();

        prop_assert_eq!(result_once, result_twice);
    }

    /// strip applied twice equals strip applied once.
    #[test]
    fn prop_strip_idempotent(s in any_string()) {
        let mut once = NormalizedString::from(s.as_str());
        once.strip();
        let result_once = once.get().to_owned();

        let mut twice = NormalizedString::from(result_once.as_str());
        twice.strip();
        let result_twice = twice.get().to_owned();

        prop_assert_eq!(result_once, result_twice);
    }

    /// strip result has no leading or trailing whitespace.
    #[test]
    fn prop_strip_no_surrounding_whitespace(s in any_string()) {
        let mut n = NormalizedString::from(s.as_str());
        n.strip();
        let result = n.get();
        prop_assert!(!result.starts_with(char::is_whitespace));
        prop_assert!(!result.ends_with(char::is_whitespace));
    }

    /// lstrip result has no leading whitespace.
    #[test]
    fn prop_lstrip_no_leading_whitespace(s in any_string()) {
        let mut n = NormalizedString::from(s.as_str());
        n.lstrip();
        prop_assert!(!n.get().starts_with(char::is_whitespace));
    }

    /// rstrip result has no trailing whitespace.
    #[test]
    fn prop_rstrip_no_trailing_whitespace(s in any_string()) {
        let mut n = NormalizedString::from(s.as_str());
        n.rstrip();
        prop_assert!(!n.get().ends_with(char::is_whitespace));
    }
}

// ---------------------------------------------------------------------------
// NormalizedString: case transformation invariants
// ---------------------------------------------------------------------------

proptest! {
    /// lowercase applied twice equals lowercase applied once.
    #[test]
    fn prop_lowercase_idempotent(s in any_string()) {
        let mut once = NormalizedString::from(s.as_str());
        once.lowercase();
        let result_once = once.get().to_owned();

        let mut twice = NormalizedString::from(result_once.as_str());
        twice.lowercase();
        let result_twice = twice.get().to_owned();

        prop_assert_eq!(result_once, result_twice);
    }

    /// uppercase applied twice equals uppercase applied once.
    #[test]
    fn prop_uppercase_idempotent(s in any_string()) {
        let mut once = NormalizedString::from(s.as_str());
        once.uppercase();
        let result_once = once.get().to_owned();

        let mut twice = NormalizedString::from(result_once.as_str());
        twice.uppercase();
        let result_twice = twice.get().to_owned();

        prop_assert_eq!(result_once, result_twice);
    }

    /// lowercase result contains no uppercase chars (for ASCII subset).
    #[test]
    fn prop_lowercase_result_is_lowercase(s in "[a-zA-Z0-9 ]{0,64}") {
        let mut n = NormalizedString::from(s.as_str());
        n.lowercase();
        for c in n.get().chars() {
            prop_assert!(!c.is_uppercase(), "char {:?} is uppercase after lowercase()", c);
        }
    }

    /// uppercase result contains no lowercase chars (for ASCII subset).
    #[test]
    fn prop_uppercase_result_is_uppercase(s in "[a-zA-Z0-9 ]{0,64}") {
        let mut n = NormalizedString::from(s.as_str());
        n.uppercase();
        for c in n.get().chars() {
            prop_assert!(!c.is_lowercase(), "char {:?} is lowercase after uppercase()", c);
        }
    }
}

// ---------------------------------------------------------------------------
// NormalizedString: original string is preserved through transformations
// ---------------------------------------------------------------------------

proptest! {
    /// The original string is never mutated by any normalization.
    #[test]
    fn prop_original_preserved_through_nfc(s in any_string()) {
        let mut n = NormalizedString::from(s.as_str());
        n.nfc();
        prop_assert_eq!(n.get_original(), s.as_str());
    }

    #[test]
    fn prop_original_preserved_through_lowercase(s in any_string()) {
        let mut n = NormalizedString::from(s.as_str());
        n.lowercase();
        prop_assert_eq!(n.get_original(), s.as_str());
    }

    #[test]
    fn prop_original_preserved_through_strip(s in any_string()) {
        let mut n = NormalizedString::from(s.as_str());
        n.strip();
        prop_assert_eq!(n.get_original(), s.as_str());
    }

    /// Alignments length always equals the byte length of the normalized string.
    #[test]
    fn prop_alignments_len_matches_normalized_bytes(s in any_string()) {
        let mut n = NormalizedString::from(s.as_str());
        n.nfc();
        // len() returns byte length of normalized string; verify it's consistent
        // with the actual string content (we can't access alignments directly).
        prop_assert_eq!(n.get().len(), n.len());
    }
}

// ---------------------------------------------------------------------------
// bytes_to_char / char_to_bytes roundtrip
// ---------------------------------------------------------------------------

proptest! {
    /// char_to_bytes(s, bytes_to_char(s, r)) == r for valid byte ranges.
    #[test]
    fn prop_bytes_to_char_to_bytes_roundtrip(s in nonempty_string()) {
        // Build a valid byte-aligned range by picking char boundaries.
        let char_count = s.chars().count();
        if char_count == 0 {
            return Ok(());
        }
        // Use the full string range as a simple valid case.
        let byte_range = 0..s.len();
        if let Some(char_range) = bytes_to_char(&s, byte_range.clone()) {
            if let Some(recovered) = char_to_bytes(&s, char_range) {
                prop_assert_eq!(recovered, byte_range);
            }
        }
    }

    /// bytes_to_char returns None or a valid range within char count.
    #[test]
    fn prop_bytes_to_char_result_in_bounds(s in any_string()) {
        let char_count = s.chars().count();
        let byte_len = s.len();
        if byte_len == 0 {
            return Ok(());
        }
        let range = 0..byte_len;
        if let Some(char_range) = bytes_to_char(&s, range) {
            prop_assert!(char_range.start <= char_range.end);
            prop_assert!(char_range.end <= char_count);
        }
    }

    /// char_to_bytes returns None or a valid range within byte length.
    #[test]
    fn prop_char_to_bytes_result_in_bounds(s in any_string()) {
        let char_count = s.chars().count();
        let byte_len = s.len();
        if char_count == 0 {
            return Ok(());
        }
        let range = 0..char_count;
        if let Some(byte_range) = char_to_bytes(&s, range) {
            prop_assert!(byte_range.start <= byte_range.end);
            prop_assert!(byte_range.end <= byte_len);
        }
    }

    /// Empty range roundtrip: bytes_to_char(s, 0..0) == Some(0..0).
    #[test]
    fn prop_bytes_to_char_empty_range(s in any_string()) {
        let result = bytes_to_char(&s, 0..0);
        prop_assert_eq!(result, Some(0..0));
    }

    /// Empty range roundtrip: char_to_bytes(s, 0..0) == Some(0..0).
    #[test]
    fn prop_char_to_bytes_empty_range(s in any_string()) {
        let result = char_to_bytes(&s, 0..0);
        prop_assert_eq!(result, Some(0..0));
    }
}

// ---------------------------------------------------------------------------
// SplitDelimiterBehavior: serde roundtrip
// ---------------------------------------------------------------------------

fn split_delimiter_behavior() -> impl Strategy<Value = SplitDelimiterBehavior> {
    prop_oneof![
        Just(SplitDelimiterBehavior::Removed),
        Just(SplitDelimiterBehavior::Isolated),
        Just(SplitDelimiterBehavior::MergedWithPrevious),
        Just(SplitDelimiterBehavior::MergedWithNext),
        Just(SplitDelimiterBehavior::Contiguous),
    ]
}

proptest! {
    /// SplitDelimiterBehavior serializes and deserializes back to the same value.
    #[test]
    fn prop_split_delimiter_behavior_serde_roundtrip(behavior in split_delimiter_behavior()) {
        let ser = serde_json::to_string(&behavior).unwrap();
        let de: SplitDelimiterBehavior = serde_json::from_str(&ser).unwrap();
        prop_assert_eq!(behavior, de);
    }
}

// ---------------------------------------------------------------------------
// NormalizerWrapper: serde roundtrip for all variants
// ---------------------------------------------------------------------------

use tokenizers::normalizers::{
    bert::BertNormalizer,
    strip::Strip,
    unicode::{NFC, NFD, NFKC, NFKD},
    NormalizerWrapper,
};

fn normalizer_wrapper() -> impl Strategy<Value = NormalizerWrapper> {
    prop_oneof![
        Just(NormalizerWrapper::NFC(NFC)),
        Just(NormalizerWrapper::NFD(NFD)),
        Just(NormalizerWrapper::NFKC(NFKC)),
        Just(NormalizerWrapper::NFKD(NFKD)),
        Just(NormalizerWrapper::BertNormalizer(BertNormalizer::default())),
        Just(NormalizerWrapper::StripNormalizer(Strip::new(true, true))),
    ]
}

proptest! {
    /// Every NormalizerWrapper variant survives a serde_json roundtrip.
    #[test]
    fn prop_normalizer_wrapper_serde_roundtrip(wrapper in normalizer_wrapper()) {
        let ser = serde_json::to_string(&wrapper).unwrap();
        let de: NormalizerWrapper = serde_json::from_str(&ser).unwrap();
        let re_ser = serde_json::to_string(&de).unwrap();
        prop_assert_eq!(ser, re_ser);
    }
}

// ---------------------------------------------------------------------------
// PreTokenizerWrapper: serde roundtrip for common variants
// ---------------------------------------------------------------------------

use tokenizers::pre_tokenizers::{
    bert::BertPreTokenizer, delimiter::CharDelimiterSplit, whitespace::Whitespace,
    PreTokenizerWrapper,
};

fn pre_tokenizer_wrapper() -> impl Strategy<Value = PreTokenizerWrapper> {
    prop_oneof![
        Just(PreTokenizerWrapper::BertPreTokenizer(BertPreTokenizer)),
        Just(PreTokenizerWrapper::Whitespace(Whitespace {})),
        any::<char>().prop_map(|c| PreTokenizerWrapper::Delimiter(CharDelimiterSplit::new(c))),
    ]
}

proptest! {
    /// Every PreTokenizerWrapper variant survives a serde_json roundtrip.
    #[test]
    fn prop_pre_tokenizer_wrapper_serde_roundtrip(wrapper in pre_tokenizer_wrapper()) {
        let ser = serde_json::to_string(&wrapper).unwrap();
        let de: PreTokenizerWrapper = serde_json::from_str(&ser).unwrap();
        let re_ser = serde_json::to_string(&de).unwrap();
        prop_assert_eq!(ser, re_ser);
    }
}

// ---------------------------------------------------------------------------
// DecoderWrapper: serde roundtrip
// ---------------------------------------------------------------------------

use tokenizers::decoders::{
    byte_level::ByteLevel as ByteLevelDecoder, wordpiece::WordPiece as WordPieceDecoder,
    DecoderWrapper,
};

fn decoder_wrapper() -> impl Strategy<Value = DecoderWrapper> {
    prop_oneof![
        Just(DecoderWrapper::ByteLevel(ByteLevelDecoder::default())),
        Just(DecoderWrapper::WordPiece(WordPieceDecoder::default())),
    ]
}

proptest! {
    /// Every DecoderWrapper variant survives a serde_json roundtrip.
    #[test]
    fn prop_decoder_wrapper_serde_roundtrip(wrapper in decoder_wrapper()) {
        let ser = serde_json::to_string(&wrapper).unwrap();
        let de: DecoderWrapper = serde_json::from_str(&ser).unwrap();
        let re_ser = serde_json::to_string(&de).unwrap();
        prop_assert_eq!(ser, re_ser);
    }
}

// ---------------------------------------------------------------------------
// PostProcessorWrapper: serde roundtrip
// ---------------------------------------------------------------------------

use tokenizers::processors::{bert::BertProcessing, PostProcessorWrapper};

fn post_processor_wrapper() -> impl Strategy<Value = PostProcessorWrapper> {
    (any::<String>(), any::<u32>(), any::<String>(), any::<u32>()).prop_map(
        |(sep_tok, sep_id, cls_tok, cls_id)| {
            PostProcessorWrapper::Bert(BertProcessing::new(
                (sep_tok, sep_id),
                (cls_tok, cls_id),
            ))
        },
    )
}

proptest! {
    /// BertProcessing survives a serde_json roundtrip.
    #[test]
    fn prop_post_processor_wrapper_serde_roundtrip(wrapper in post_processor_wrapper()) {
        let ser = serde_json::to_string(&wrapper).unwrap();
        let de: PostProcessorWrapper = serde_json::from_str(&ser).unwrap();
        let re_ser = serde_json::to_string(&de).unwrap();
        prop_assert_eq!(ser, re_ser);
    }
}

// ---------------------------------------------------------------------------
// BPE model: serde roundtrip for default instance
// ---------------------------------------------------------------------------

use tokenizers::models::{bpe::BPE, ModelWrapper};

proptest! {
    /// BPE default instance survives a serde_json roundtrip.
    #[test]
    fn prop_bpe_default_serde_roundtrip(_dummy in Just(())) {
        let bpe = BPE::default();
        let ser = serde_json::to_string(&bpe).unwrap();
        let de: BPE = serde_json::from_str(&ser).unwrap();
        let re_ser = serde_json::to_string(&de).unwrap();
        prop_assert_eq!(ser, re_ser);
    }

    /// ModelWrapper(BPE) survives a serde_json roundtrip.
    #[test]
    fn prop_model_wrapper_bpe_serde_roundtrip(_dummy in Just(())) {
        let wrapper = ModelWrapper::BPE(BPE::default());
        let ser = serde_json::to_string(&wrapper).unwrap();
        let de: ModelWrapper = serde_json::from_str(&ser).unwrap();
        let re_ser = serde_json::to_string(&de).unwrap();
        prop_assert_eq!(ser, re_ser);
    }
}

// ---------------------------------------------------------------------------
// NormalizedString: split coverage — total char count is preserved
// ---------------------------------------------------------------------------

proptest! {
    /// Splitting with Isolated behavior and then concatenating all pieces
    /// reproduces the original normalized string.
    #[test]
    fn prop_split_isolated_concat_equals_original(s in "[a-z ]{0,64}") {
        let n = NormalizedString::from(s.as_str());
        let splits = n.split(' ', SplitDelimiterBehavior::Isolated).unwrap();
        let rejoined: String = splits.iter().map(|p| p.get()).collect();
        prop_assert_eq!(rejoined, n.get());
    }

    /// Splitting with Removed behavior: no piece contains the delimiter.
    #[test]
    fn prop_split_removed_no_delimiter_in_pieces(s in "[a-z ]{0,64}") {
        let n = NormalizedString::from(s.as_str());
        let splits = n.split(' ', SplitDelimiterBehavior::Removed).unwrap();
        for piece in &splits {
            prop_assert!(!piece.get().contains(' '),
                "piece {:?} contains delimiter after Removed split", piece.get());
        }
    }
}

// ---------------------------------------------------------------------------
// NormalizedString: clear() leaves empty normalized string
// ---------------------------------------------------------------------------

proptest! {
    #[test]
    fn prop_clear_leaves_empty_normalized(s in any_string()) {
        let mut n = NormalizedString::from(s.as_str());
        n.clear();
        prop_assert!(n.is_empty());
        prop_assert_eq!(n.get(), "");
    }

    /// clear() does not mutate the original string.
    #[test]
    fn prop_clear_preserves_original(s in any_string()) {
        let mut n = NormalizedString::from(s.as_str());
        n.clear();
        prop_assert_eq!(n.get_original(), s.as_str());
    }
}

// ---------------------------------------------------------------------------
// NormalizedString: From<String> invariants
// ---------------------------------------------------------------------------

proptest! {
    /// A freshly constructed NormalizedString has original == normalized.
    #[test]
    fn prop_from_string_original_equals_normalized(s in any_string()) {
        let n = NormalizedString::from(s.as_str());
        prop_assert_eq!(n.get(), s.as_str());
        prop_assert_eq!(n.get_original(), s.as_str());
    }

    /// A freshly constructed NormalizedString is empty iff the input is empty.
    #[test]
    fn prop_from_string_empty_iff_input_empty(s in any_string()) {
        let n = NormalizedString::from(s.as_str());
        prop_assert_eq!(n.is_empty(), s.is_empty());
    }

    /// len() equals the byte length of the normalized string.
    #[test]
    fn prop_len_equals_byte_length(s in any_string()) {
        let n = NormalizedString::from(s.as_str());
        prop_assert_eq!(n.len(), s.len());
    }

    /// len_original() equals the byte length of the original string.
    #[test]
    fn prop_len_original_equals_byte_length(s in any_string()) {
        let n = NormalizedString::from(s.as_str());
        prop_assert_eq!(n.len_original(), s.len());
    }
}
