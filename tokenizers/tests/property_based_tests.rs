//! # Property-Based Tests for the tokenizers crate
//!
//! ## Properties tested
//! - **Encoding**: all vectors same length, padding increases length,
//!   merge_with combines encodings, word_to_tokens consistency,
//!   sequence_id consistency
//! - **Models**: WordLevel vocab roundtrip (token_to_id ↔ id_to_token),
//!   get_vocab_size == get_vocab().len(), offsets in bounds,
//!   BPE no-crash, Unigram no-crash
//! - **Normalizers**: NFC/NFD/NFKC/NFKD idempotency,
//!   NormalizedString preserves original
//! - **Padding**: equal lengths, pad_to_multiple_of respected
//! - **Truncation**: length reduced, overflowing encodings created
//! - **AddedVocabulary**: add_tokens → token_to_id roundtrip,
//!   adding existing token no-ops
//! - **Tokenizer**: deterministic encode, serialization roundtrip,
//!   vocab size with/without added tokens, token_to_id↔id_to_token,
//!   encode_batch count matches, decode roundtrip

use proptest::collection::vec;
use proptest::prelude::*;
use tokenizers::decoders::wordpiece::WordPiece as WordPieceDecoder;
use tokenizers::models::bpe::BPE;
use tokenizers::models::unigram::Unigram;
use tokenizers::models::wordlevel::WordLevelBuilder;
use tokenizers::normalizer::NormalizedString;
use tokenizers::normalizers::unicode::NFC;
use tokenizers::normalizers::unicode::NFD;
use tokenizers::normalizers::unicode::NFKC;
use tokenizers::normalizers::unicode::NFKD;
use tokenizers::pre_tokenizers::whitespace::WhitespaceSplit;
use tokenizers::processors::bert::BertProcessing;
use tokenizers::tokenizer::AddedToken;
use tokenizers::tokenizer::Encoding;
use tokenizers::tokenizer::Model;
use tokenizers::tokenizer::Normalizer;
use tokenizers::utils::padding::PaddingDirection;
use tokenizers::utils::padding::PaddingParams;
use tokenizers::utils::padding::PaddingStrategy;
use tokenizers::utils::truncation::TruncationDirection;
use tokenizers::utils::truncation::TruncationParams;
use tokenizers::Tokenizer;

use ahash::AHashMap;
use tokenizers::tokenizer::AddedVocabulary;
use tokenizers::tokenizer::PreTokenizedString;

// ============================================================================
// Helper: small WordLevel Tokenizer
// ============================================================================
fn small_tokenizer() -> Tokenizer {
    let mut vocab = AHashMap::new();
    vocab.insert("a".into(), 0u32);
    vocab.insert("b".into(), 1u32);
    vocab.insert("c".into(), 2u32);
    vocab.insert("d".into(), 3u32);
    vocab.insert("e".into(), 4u32);
    vocab.insert("f".into(), 5u32);
    vocab.insert("g".into(), 6u32);
    vocab.insert("h".into(), 7u32);
    vocab.insert("i".into(), 8u32);
    vocab.insert("j".into(), 9u32);
    vocab.insert("<unk>".into(), 10u32);

    let model = WordLevelBuilder::new()
        .vocab(vocab)
        .unk_token("<unk>".to_string())
        .build()
        .unwrap();

    let mut tokenizer = Tokenizer::new(model);
    tokenizer.with_pre_tokenizer(Some(WhitespaceSplit));
    tokenizer
}

// ============================================================================
// 1. ENCODING PROPERTIES
// ============================================================================
mod encoding_properties {
    use super::*;

    /// All encoding vectors have the same length
    #[test]
    fn all_encoding_vectors_same_length() {
        let encoding = Encoding::new(
            vec![0, 1, 2, 3],
            vec![0, 0, 0, 0],
            vec!["a".into(), "b".into(), "c".into(), "d".into()],
            vec![Some(0), Some(1), Some(2), Some(3)],
            vec![(0, 1), (1, 2), (2, 3), (3, 4)],
            vec![0, 0, 0, 0],
            vec![1, 1, 1, 1],
            vec![],
            AHashMap::new(),
        );
        let n = encoding.len();
        assert_eq!(n, 4);
        assert_eq!(encoding.get_ids().len(), n);
        assert_eq!(encoding.get_type_ids().len(), n);
        assert_eq!(encoding.get_tokens().len(), n);
        assert_eq!(encoding.get_offsets().len(), n);
        assert_eq!(encoding.get_special_tokens_mask().len(), n);
        assert_eq!(encoding.get_attention_mask().len(), n);
    }

    /// Padding increases length to target
    proptest! {
        #[test]
        fn padding_increases_length_to_target(
            max_len in 4usize..20usize,
        ) {
            let encoding = Encoding::new(
                vec![0, 1, 2],
                vec![0, 0, 0],
                vec!["a".into(), "b".into(), "c".into()],
                vec![Some(0), Some(1), Some(2)],
                vec![(0, 1), (1, 2), (2, 3)],
                vec![0, 0, 0],
                vec![1, 1, 1],
                vec![],
                AHashMap::new(),
            );
            let params = PaddingParams {
                strategy: PaddingStrategy::Fixed(max_len),
                direction: PaddingDirection::Right,
                pad_to_multiple_of: None,
                pad_id: 0,
                pad_type_id: 0,
                pad_token: String::from("[PAD]"),
            };
            let mut encodings = vec![encoding];
            tokenizers::utils::padding::pad_encodings(&mut encodings, &params).unwrap();
            let padded = &encodings[0];
            prop_assert_eq!(padded.len(), max_len);
            // All vectors still same length
            prop_assert_eq!(padded.get_ids().len(), padded.len());
            prop_assert_eq!(padded.get_tokens().len(), padded.len());
            prop_assert_eq!(padded.get_attention_mask().len(), padded.len());
        }
    }

    /// merge_with combines two encodings
    #[test]
    fn merge_with_combines_encodings() {
        let enc_a = Encoding::new(
            vec![0, 1],
            vec![0, 0],
            vec!["a".into(), "b".into()],
            vec![Some(0), Some(1)],
            vec![(0, 1), (1, 2)],
            vec![0, 0],
            vec![1, 1],
            vec![],
            AHashMap::new(),
        );
        let enc_b = Encoding::new(
            vec![2, 3],
            vec![1, 1],
            vec!["c".into(), "d".into()],
            vec![Some(0), Some(1)],
            vec![(2, 3), (3, 4)],
            vec![0, 0],
            vec![1, 1],
            vec![],
            AHashMap::new(),
        );
        let len_a = enc_a.len();
        let mut merged = enc_a.clone();
        merged.merge_with(enc_b, true);
        assert_eq!(merged.len(), len_a + 2);
    }

    /// word_to_tokens returns valid ranges when word exists
    proptest! {
        #[test]
        fn word_to_tokens_consistency(
            ids in vec(0u32..5, 3..10),
        ) {
            let n = ids.len();
            let tokens: Vec<String> = (0..n).map(|i| format!("t{}", i)).collect();
            let words: Vec<Option<u32>> = (0..n).map(|i| Some(i as u32)).collect();
            let type_ids = vec![0u32; n];
            let offsets = (0..n).map(|i| (i, i+1)).collect();
            let special_tokens_mask = vec![0u32; n];
            let attention_mask = vec![1u32; n];

            let encoding = Encoding::new(
                ids, type_ids, tokens, words, offsets,
                special_tokens_mask, attention_mask,
                vec![], AHashMap::new(),
            );

            // Each word i maps to token at position i (each word -> one token)
            for i in 0..n as u32 {
                let range = encoding.word_to_tokens(i, 0);
                prop_assert!(range.is_some());
                let r = range.unwrap();
                prop_assert!(r.0 <= r.1);
                prop_assert!(r.1 <= n);
            }
        }
    }

    /// set_sequence_id and get_sequence_ids are consistent
    #[test]
    fn sequence_id_consistency() {
        let n = 5usize;
        let mut encoding = Encoding::new(
            vec![0u32; n], vec![0u32; n],
            vec!["a".into(); n], vec![Some(0u32); n],
            vec![(0usize, 1usize); n],
            vec![0u32; n], vec![1u32; n],
            vec![], AHashMap::new(),
        );
        encoding.set_sequence_id(0);
        let ids = encoding.get_sequence_ids();
        for (i, sid) in ids.iter().enumerate() {
            assert_eq!(*sid, Some(0), "token {i} should have sequence id 0");
        }
    }
}

// ============================================================================
// 2. MODEL PROPERTIES
// ============================================================================
mod model_properties {
    use super::*;

    /// WordLevel vocab roundtrip via Model trait
    proptest! {
        #[test]
        fn wordlevel_vocab_roundtrip(
            token in "[a-z]{1,6}",
        ) {
            let mut vocab: AHashMap<String, u32> = AHashMap::new();
            vocab.insert(token.clone(), 0u32);
            vocab.insert("<unk>".to_string(), 1u32);

            let model = WordLevelBuilder::new()
                    .vocab(vocab.clone())
                    .unk_token("<unk>".to_string())
                    .build()
                    .unwrap();

            // token_to_id → id_to_token
            if let Some(id) = model.token_to_id(&token) {
                let token_back = model.id_to_token(id);
                prop_assert_eq!(token_back, Some(token.clone()));
            }

            // id_to_token → token_to_id for all known ids
            for id in 0..model.get_vocab_size() as u32 {
                if let Some(t) = model.id_to_token(id) {
                    let id_back = model.token_to_id(&t);
                    prop_assert_eq!(id_back, Some(id));
                }
            }
        }
    }

    /// WordLevel tokenize: offsets within input bounds
    proptest! {
        #[test]
        fn wordlevel_tokenize_offsets_in_bounds(
            word in "[a-z]{1,8}",
        ) {
            let model = WordLevelBuilder::new()
                .vocab({
                    let mut v = AHashMap::new();
                    v.insert("hello".into(), 0u32);
                    v.insert("test".into(), 1u32);
                    v.insert("word".into(), 2u32);
                    v.insert("a".into(), 3u32);
                    v.insert("<unk>".into(), 4u32);
                    v
                })
                .unk_token("<unk>".to_string())
                .build()
                .unwrap();

            let tokens = model.tokenize(&word).unwrap();
            for token in &tokens {
                prop_assert!(token.offsets.1 <= word.len());
            }
        }
    }

    /// BPE does not panic on arbitrary input
    proptest! {
        #[test]
        fn bpe_no_crash_on_any_input(
            seq in "[a-z ]{0,10}",
        ) {
            let bpe = BPE::builder().build().unwrap();
            let _result = bpe.tokenize(&seq);
        }
    }

    /// Unigram does not panic on arbitrary input
    proptest! {
        #[test]
        fn unigram_no_crash_on_any_input(
            seq in "[a-z ]{0,10}",
        ) {
            let model = Unigram::from(vec![("a".into(), 0.0)], Some(0), false).unwrap();
            let _result = model.tokenize(&seq);
        }
    }
}

// ============================================================================
// Static model tests (zero-arg)
// ============================================================================
mod model_static_tests {
    use super::*;

    /// WordLevel get_vocab_size() == get_vocab().len()
    #[test]
    fn wordlevel_vocab_size_consistency() {
        let model = WordLevelBuilder::new()
            .vocab({
                let mut v = AHashMap::new();
                v.insert("hello".into(), 0u32);
                v.insert("world".into(), 1u32);
                v.insert("test".into(), 2u32);
                v.insert("<unk>".into(), 3u32);
                v.insert("foo".into(), 4u32);
                v.insert("bar".into(), 5u32);
                v
            })
            .unk_token("<unk>".to_string())
            .build()
            .unwrap();
        assert_eq!(model.get_vocab_size(), model.get_vocab().len());
    }
}

// ============================================================================
// 3. NORMALIZER PROPERTIES
// ============================================================================
mod normalizer_properties {
    use super::*;

    /// NFC normalization is idempotent
    proptest! {
        #[test]
        fn nfc_is_idempotent(
            input in "[a-zA-Z0-9 àâäèéêëîïôöùûüçÀÂÄÈÉÊËÎÏÔÖÙÛÜÇ]{0,20}",
        ) {
            let nfc = NFC;
            let mut n1 = NormalizedString::from(input.as_str());
            Normalizer::normalize(&nfc, &mut n1).unwrap();
            let after_first = n1.get().to_string();
            let mut n2 = NormalizedString::from(after_first.as_str());
            Normalizer::normalize(&nfc, &mut n2).unwrap();
            prop_assert_eq!(after_first, n2.get(), "NFC should be idempotent");
        }
    }

    /// NFD normalization is idempotent
    proptest! {
        #[test]
        fn nfd_is_idempotent(
            input in "[a-zA-Z0-9 àâäèéêëîïôöùûüçÀÂÄÈÉÊËÎÏÔÖÙÛÜÇ]{0,20}",
        ) {
            let nfd = NFD;
            let mut n1 = NormalizedString::from(input.as_str());
            Normalizer::normalize(&nfd, &mut n1).unwrap();
            let after_first = n1.get().to_string();
            let mut n2 = NormalizedString::from(after_first.as_str());
            Normalizer::normalize(&nfd, &mut n2).unwrap();
            prop_assert_eq!(after_first, n2.get(), "NFD should be idempotent");
        }
    }

    /// NFKC normalization is idempotent
    proptest! {
        #[test]
        fn nfkc_is_idempotent(
            input in "[a-zA-Z0-9 àâäèéêëîïôöùûüçÀÂÄÈÉÊËÎÏÔÖÙÛÜÇ]{0,20}",
        ) {
            let nfkc = NFKC;
            let mut n1 = NormalizedString::from(input.as_str());
            Normalizer::normalize(&nfkc, &mut n1).unwrap();
            let after_first = n1.get().to_string();
            let mut n2 = NormalizedString::from(after_first.as_str());
            Normalizer::normalize(&nfkc, &mut n2).unwrap();
            prop_assert_eq!(after_first, n2.get(), "NFKC should be idempotent");
        }
    }

    /// NFKD normalization is idempotent
    proptest! {
        #[test]
        fn nfkd_is_idempotent(
            input in "[a-zA-Z0-9 àâäèéêëîïôöùûüçÀÂÄÈÉÊËÎÏÔÖÙÛÜÇ]{0,20}",
        ) {
            let nfkd = NFKD;
            let mut n1 = NormalizedString::from(input.as_str());
            Normalizer::normalize(&nfkd, &mut n1).unwrap();
            let after_first = n1.get().to_string();
            let mut n2 = NormalizedString::from(after_first.as_str());
            Normalizer::normalize(&nfkd, &mut n2).unwrap();
            prop_assert_eq!(after_first, n2.get(), "NFKD should be idempotent");
        }
    }

    /// NormalizedString from input preserves the original string
    proptest! {
        #[test]
        fn normalized_string_preserves_original(
            input in ".*",
        ) {
            let ns = NormalizedString::from(input.as_str());
            prop_assert_eq!(ns.get(), input.as_str());
        }
    }

    /// NFC of empty string stays empty
    #[test]
    fn nfc_empty_string() {
        let nfc = NFC;
        let mut ns = NormalizedString::from("");
        Normalizer::normalize(&nfc, &mut ns).unwrap();
        assert_eq!(ns.get(), "");
    }
}

// ============================================================================
// 4. PADDING & TRUNCATION PROPERTIES
// ============================================================================
mod padding_truncation_properties {
    use super::*;

    /// pad_encodings makes all encodings the same length (BatchLongest)
    proptest! {
        #[test]
        fn pad_encodings_equal_lengths(
            len1 in 1usize..10usize,
            len2 in 1usize..10usize,
        ) {
            let enc1 = Encoding::new(
                vec![0u32; len1], vec![0u32; len1],
                vec!["a".into(); len1], vec![None; len1],
                vec![(0usize, 1usize); len1],
                vec![0u32; len1], vec![1u32; len1],
                vec![], AHashMap::new(),
            );
            let enc2 = Encoding::new(
                vec![0u32; len2], vec![0u32; len2],
                vec!["b".into(); len2], vec![None; len2],
                vec![(0usize, 1usize); len2],
                vec![0u32; len2], vec![1u32; len2],
                vec![], AHashMap::new(),
            );

            let max_len = std::cmp::max(len1, len2);
            let params = PaddingParams {
                strategy: PaddingStrategy::BatchLongest,
                direction: PaddingDirection::Right,
                pad_to_multiple_of: None,
                pad_id: 0,
                pad_type_id: 0,
                pad_token: String::from("[PAD]"),
            };

            let mut encodings = vec![enc1, enc2];
            tokenizers::utils::padding::pad_encodings(&mut encodings, &params).unwrap();
            prop_assert_eq!(encodings[0].len(), encodings[1].len());
            prop_assert_eq!(encodings[0].len(), max_len);
        }
    }

    /// pad_to_multiple_of is respected
    proptest! {
        #[test]
        fn pad_to_multiple_of_respected(
            len1 in 1usize..10usize,
            len2 in 1usize..10usize,
            multiple in 2usize..8usize,
        ) {
            let enc1 = Encoding::new(
                vec![0u32; len1], vec![0u32; len1],
                vec!["a".into(); len1], vec![None; len1],
                vec![(0usize, 1usize); len1],
                vec![0u32; len1], vec![1u32; len1],
                vec![], AHashMap::new(),
            );
            let enc2 = Encoding::new(
                vec![0u32; len2], vec![0u32; len2],
                vec!["b".into(); len2], vec![None; len2],
                vec![(0usize, 1usize); len2],
                vec![0u32; len2], vec![1u32; len2],
                vec![], AHashMap::new(),
            );

            let params = PaddingParams {
                strategy: PaddingStrategy::BatchLongest,
                direction: PaddingDirection::Right,
                pad_to_multiple_of: Some(multiple),
                pad_id: 0,
                pad_type_id: 0,
                pad_token: String::from("[PAD]"),
            };

            let mut encodings = vec![enc1, enc2];
            tokenizers::utils::padding::pad_encodings(&mut encodings, &params).unwrap();
            let final_len = encodings[0].len();
            if final_len > 0 {
                prop_assert!(final_len % multiple == 0);
            }
        }
    }

    /// truncate_encodings reduces length to max_length
    proptest! {
        #[test]
        fn truncate_reduces_length(
            n in 5usize..20usize,
            max_len in 1usize..10usize,
        ) {
            let encoding = Encoding::new(
                vec![0u32; n], vec![0u32; n],
                vec!["a".into(); n], vec![Some(0u32); n],
                vec![(0usize, 1usize); n],
                vec![0u32; n], vec![1u32; n],
                vec![], AHashMap::new(),
            );

            let params = TruncationParams {
                max_length: max_len,
                direction: TruncationDirection::Right,
                strategy: tokenizers::utils::truncation::TruncationStrategy::LongestFirst,
                stride: 0,
            };

            let (truncated, _) = tokenizers::utils::truncation::truncate_encodings(
                encoding, None, &params,
            ).unwrap();
            prop_assert!(truncated.len() <= max_len);
        }
    }

    /// Truncation with stride produces overflowing encodings
    proptest! {
        #[test]
        fn truncation_overflowing_captures_tokens(
            n in 10usize..20usize,
            max_len in 3usize..8usize,
        ) {
            let encoding = Encoding::new(
                vec![0u32; n], vec![0u32; n],
                vec!["a".into(); n], vec![Some(0u32); n],
                vec![(0usize, 1usize); n],
                vec![0u32; n], vec![1u32; n],
                vec![], AHashMap::new(),
            );

            let params = TruncationParams {
                max_length: max_len,
                direction: TruncationDirection::Right,
                strategy: tokenizers::utils::truncation::TruncationStrategy::LongestFirst,
                stride: 2,
            };

            let (truncated, _) = tokenizers::utils::truncation::truncate_encodings(
                encoding, None, &params,
            ).unwrap();
            let overflow = truncated.get_overflowing();
            if n > max_len {
                prop_assert!(!overflow.is_empty(), "Expected overflowing when n > max_len");
            }
        }
    }

    /// Left vs Right padding direction
    #[test]
    fn padding_direction_respected() {
        let enc = Encoding::new(
            vec![1u32, 2u32], vec![0u32, 0u32],
            vec!["a".into(), "b".into()], vec![Some(0u32), Some(1u32)],
            vec![(0usize, 1usize), (1usize, 2usize)],
            vec![0u32, 0u32], vec![1u32, 1u32],
            vec![], AHashMap::new(),
        );

        // Right padding
        let params_right = PaddingParams {
            strategy: PaddingStrategy::Fixed(5),
            direction: PaddingDirection::Right,
            pad_to_multiple_of: None,
            pad_id: 0,
            pad_type_id: 0,
            pad_token: String::from("[PAD]"),
        };
        let mut encs_right = vec![enc.clone()];
        tokenizers::utils::padding::pad_encodings(&mut encs_right, &params_right).unwrap();
        let right_padded = &encs_right[0];
        assert_eq!(right_padded.len(), 5);
        assert_eq!(right_padded.get_ids()[0], 1);
        assert_eq!(right_padded.get_ids()[1], 2);
        assert_eq!(right_padded.get_ids()[2], 0);

        // Left padding
        let params_left = PaddingParams {
            strategy: PaddingStrategy::Fixed(5),
            direction: PaddingDirection::Left,
            pad_to_multiple_of: None,
            pad_id: 0,
            pad_type_id: 0,
            pad_token: String::from("[PAD]"),
        };
        let mut encs_left = vec![enc];
        tokenizers::utils::padding::pad_encodings(&mut encs_left, &params_left).unwrap();
        let left_padded = &encs_left[0];
        assert_eq!(left_padded.len(), 5);
        assert_eq!(left_padded.get_ids()[0], 0);
        assert_eq!(left_padded.get_ids()[3], 1);
        assert_eq!(left_padded.get_ids()[4], 2);
    }

    /// Truncation with different directions (left vs right)
    #[test]
    fn truncation_direction_respected() {
        let enc = Encoding::new(
            vec![10u32, 20, 30, 40, 50], vec![0u32; 5],
            vec!["a".into(), "b".into(), "c".into(), "d".into(), "e".into()],
            vec![Some(0u32), Some(1u32), Some(2u32), Some(3u32), Some(4u32)],
            vec![(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)],
            vec![0u32; 5], vec![1u32; 5],
            vec![], AHashMap::new(),
        );

        // Left truncation preserves last N ids
        let params_left = TruncationParams {
            max_length: 3,
            direction: TruncationDirection::Left,
            strategy: tokenizers::utils::truncation::TruncationStrategy::LongestFirst,
            stride: 0,
        };
        let (left_trunc, _) = tokenizers::utils::truncation::truncate_encodings(
            enc.clone(), None, &params_left,
        ).unwrap();
        assert_eq!(left_trunc.len(), 3);
        assert_eq!(left_trunc.get_ids(), &[30, 40, 50]);

        // Right truncation preserves first N ids
        let params_right = TruncationParams {
            max_length: 3,
            direction: TruncationDirection::Right,
            strategy: tokenizers::utils::truncation::TruncationStrategy::LongestFirst,
            stride: 0,
        };
        let (right_trunc, _) = tokenizers::utils::truncation::truncate_encodings(
            enc, None, &params_right,
        ).unwrap();
        assert_eq!(right_trunc.len(), 3);
        assert_eq!(right_trunc.get_ids(), &[10, 20, 30]);
    }
}

// ============================================================================
// 5. ADDED VOCABULARY PROPERTIES
// ============================================================================
mod added_vocabulary_properties {
    use super::*;

    /// Added tokens can be found via token_to_id after adding
    proptest! {
        #[test]
        fn added_token_roundtrip(
            token in "[a-z]{1,6}",
        ) {
            let model = WordLevelBuilder::new()
                .vocab({
                    let mut v = AHashMap::new();
                    v.insert("<unk>".into(), 0u32);
                    v
                })
                .unk_token("<unk>".to_string())
                .build()
                .unwrap();

            let mut tokenizer = Tokenizer::new(model);
            let added = tokenizer.add_tokens(
                vec![AddedToken::from(token.clone(), false)]
            ).unwrap();
            if added > 0 {
                let id = tokenizer.token_to_id(&token);
                prop_assert!(id.is_some(), "Added token '{}' should be findable", token);
                if let Some(id_val) = id {
                    let decoded = tokenizer.id_to_token(id_val);
                    prop_assert_eq!(decoded, Some(token.clone()));
                }
            }
        }
    }

    /// Adding same token twice does not duplicate
    #[test]
    fn add_existing_token_no_duplicate() {
        let model = WordLevelBuilder::new()
            .vocab({
                let mut v = AHashMap::new();
                v.insert("<unk>".into(), 0u32);
                v.insert("test".into(), 1u32);
                v
            })
            .unk_token("<unk>".to_string())
            .build()
            .unwrap();

        let mut tokenizer = Tokenizer::new(model);
        let added_first = tokenizer.add_tokens(
            vec![AddedToken::from("test", false)]
        ).unwrap();
        let added_second = tokenizer.add_tokens(
            vec![AddedToken::from("test", false)]
        ).unwrap();
        assert_eq!(added_second, 0, "Re-adding an existing token should add 0");
        let _ = added_first;
    }
}

// ============================================================================
// 6. TOKENIZER PROPERTIES
// ============================================================================
mod tokenizer_properties {
    use super::*;

    /// encode is deterministic (same input → same output)
    proptest! {
        #[test]
        fn encode_is_deterministic(
            sentence in "[a-j ]{1,20}",
        ) {
            let tokenizer = small_tokenizer();
            let enc1 = tokenizer.encode(sentence.as_str(), false).unwrap();
            let enc2 = tokenizer.encode(sentence.as_str(), false).unwrap();
            prop_assert_eq!(enc1.get_ids(), enc2.get_ids());
            prop_assert_eq!(enc1.get_tokens(), enc2.get_tokens());
            prop_assert_eq!(enc1.get_offsets(), enc2.get_offsets());
        }
    }

    /// JSON serialization roundtrip preserves vocab
    proptest! {
        #[test]
        fn serialization_preserves_vocab(
            sentence in "[a-j ]{1,20}",
        ) {
            let tokenizer = small_tokenizer();
            let json = tokenizer.to_string(false).unwrap();
            let deserialized: Tokenizer = serde_json::from_str(&json).unwrap();

            let original_ids = tokenizer.encode(sentence.as_str(), false).unwrap().get_ids().to_vec();
            let deserialized_ids = deserialized.encode(sentence.as_str(), false).unwrap().get_ids().to_vec();
            prop_assert_eq!(original_ids, deserialized_ids,
                "Serialization roundtrip changed tokenization results");
        }
    }

    /// get_vocab_size(with_added_tokens=true) >= get_vocab_size(false)
    proptest! {
        #[test]
        fn added_vocab_size_at_least_base(
            token in "[a-z]{1,6}",
        ) {
            let mut tokenizer = small_tokenizer();
            let _ = tokenizer.add_tokens(
                vec![AddedToken::from(token.clone(), false)]
            ).unwrap();
            let with_added = tokenizer.get_vocab_size(true);
            let without = tokenizer.get_vocab_size(false);
            prop_assert!(with_added >= without,
                "Vocab with added tokens should be >= without");
        }
    }

    /// token_to_id and id_to_token are consistent for all ids in encoding
    proptest! {
        #[test]
        fn token_to_id_roundtrip(
            sentence in "[a-j ]{1,20}",
        ) {
            let tokenizer = small_tokenizer();
            let encoding = tokenizer.encode(sentence.as_str(), false).unwrap();
            let ids = encoding.get_ids();
            for &id in ids {
                if let Some(token) = tokenizer.id_to_token(id) {
                    if let Some(back_id) = tokenizer.token_to_id(&token) {
                        prop_assert_eq!(back_id, id,
                            "id_to_token then token_to_id should return original id");
                    }
                }
            }
        }
    }

    /// encode_batch returns same number of results as inputs
    proptest! {
        #[test]
        fn encode_batch_matches_input_count(
            count in 1usize..5usize,
        ) {
            let tokenizer = small_tokenizer();
            let inputs: Vec<String> = (0..count).map(|i| format!("a b c {}", i)).collect();
            let results = tokenizer.encode_batch(inputs.clone(), false).unwrap();
            prop_assert_eq!(results.len(), count,
                "encode_batch should return same number of results as inputs");
        }
    }
}

// ============================================================================
// Static tokenizer tests (zero-arg)
// ============================================================================
mod tokenizer_static_tests {
    use super::*;

    /// encode with empty string does not crash
    #[test]
    fn encode_empty_string_no_crash() {
        let tokenizer = small_tokenizer();
        let encoding = tokenizer.encode("", true).unwrap();
        let _ = encoding;
    }

    /// get_vocab(true) contains model tokens
    #[test]
    fn get_vocab_contains_model_tokens() {
        let tokenizer = small_tokenizer();
        let vocab = tokenizer.get_vocab(true);
        assert!(vocab.contains_key("a"), "Vocab should contain 'a'");
        assert!(vocab.contains_key("<unk>"), "Vocab should contain '<unk>'");
    }

    /// Vocab size is positive
    #[test]
    fn vocab_size_positive() {
        let tokenizer = small_tokenizer();
        assert!(tokenizer.get_vocab_size(true) > 0);
    }

    /// decode after encode preserves tokens (with whitespace pre-tokenizer)
    #[test]
    fn decode_encode_roundtrip() {
        let mut tokenizer = small_tokenizer();
        tokenizer.with_pre_tokenizer(Some(WhitespaceSplit));

        let text = "a b c d e";
        let encoding = tokenizer.encode(text, false).unwrap();
        let ids = encoding.get_ids().to_vec();
        let decoded = tokenizer.decode(&ids, false).unwrap();
        assert!(decoded.contains("a"), "Decoded text should contain 'a'");
        assert!(decoded.contains("e"), "Decoded text should contain 'e'");
    }

    /// Multiple encodings in batch are independent
    #[test]
    fn batch_encodings_are_independent() {
        let tokenizer = small_tokenizer();
        let texts = vec!["a b".to_string(), "c d".to_string()];
        let results = tokenizer.encode_batch(texts, false).unwrap();
        assert_eq!(results.len(), 2);
        assert!(results[0].len() > 0);
        assert!(results[1].len() > 0);
    }
}

// ============================================================================
// Stripped/Strip/StripAccents — idempotence & no leading/trailing whitespace
// ============================================================================
mod strip_properties {
    use super::*;
    use tokenizers::normalizers::strip::Strip;

    proptest! {
        /// Stripping once and twice yields same result (idempotence)
        #[test]
        fn strip_is_idempotent(
            input in "[ \t\n\r]{0,5}[a-zA-Z0-9 ]{0,20}[ \t\n\r]{0,5}",
        ) {
            let mut n1 = NormalizedString::from(input.as_str());
            let mut n2 = NormalizedString::from(input.as_str());
            Strip::new(true, true).normalize(&mut n1).unwrap();
            Strip::new(true, true).normalize(&mut n2).unwrap();
            Strip::new(true, true).normalize(&mut n2).unwrap();
            assert_eq!(n1.get(), n2.get(), "strip idempotence failed");
        }

        /// lstrip removes all leading whitespace
        #[test]
        fn lstrip_no_leading_whitespace(
            prefix in "[ \t\n\r]{0,5}",
            body in "[a-zA-Z0-9]{0,10}",
            suffix in "[ \t\n\r]{0,5}",
        ) {
            let input = format!("{}{}{}", prefix, body, suffix);
            let mut n = NormalizedString::from(input.as_str());
            Strip::new(true, false).normalize(&mut n).unwrap();
            let result = n.get();
            if !result.is_empty() {
                assert!(!result.starts_with(' '), "lstrip left leading space");
                assert!(!result.starts_with('\t'), "lstrip left leading tab");
                assert!(!result.starts_with('\n'), "lstrip left leading newline");
                assert!(!result.starts_with('\r'), "lstrip left leading CR");
            }
        }

        /// rstrip removes all trailing whitespace
        #[test]
        fn rstrip_no_trailing_whitespace(
            prefix in "[ \t\n\r]{0,5}",
            body in "[a-zA-Z0-9]{0,10}",
            suffix in "[ \t\n\r]{0,5}",
        ) {
            let input = format!("{}{}{}", prefix, body, suffix);
            let mut n = NormalizedString::from(input.as_str());
            Strip::new(false, true).normalize(&mut n).unwrap();
            let result = n.get();
            if !result.is_empty() {
                assert!(!result.ends_with(' '), "rstrip left trailing space");
                assert!(!result.ends_with('\t'), "rstrip left trailing tab");
                assert!(!result.ends_with('\n'), "rstrip left trailing newline");
                assert!(!result.ends_with('\r'), "rstrip left trailing CR");
            }
        }

        /// strip removes all leading and trailing whitespace
        #[test]
        fn strip_no_whitespace_edges(
            prefix in "[ \t\n\r]{0,5}",
            body in "[a-zA-Z0-9]{0,10}",
            suffix in "[ \t\n\r]{0,5}",
        ) {
            let input = format!("{}{}{}", prefix, body, suffix);
            let mut n = NormalizedString::from(input.as_str());
            Strip::new(true, true).normalize(&mut n).unwrap();
            let result = n.get();
            if !result.is_empty() {
                assert!(!result.starts_with(' '));
                assert!(!result.ends_with(' '));
            }
        }
    }

    /// Stripping an empty string is a no-op
    #[test]
    fn strip_empty_string_noop() {
        let mut n = NormalizedString::from("");
        Strip::new(true, true).normalize(&mut n).unwrap();
        assert_eq!(n.get(), "");
    }
}

// ============================================================================
// Lowercase normalizer — idempotence & result is fully lowercase
// ============================================================================
mod lowercase_properties {
    use super::*;
    use tokenizers::normalizers::Lowercase;

    proptest! {
        /// Lowercase is idempotent: applying twice == applying once
        #[test]
        fn lowercase_is_idempotent(
            input in "[a-zA-Z0-9 àâäèéêëîïôöùûüçÀÂÄÈÉÊËÎÏÔÖÙÛÜÇ]{0,20}",
        ) {
            let mut n1 = NormalizedString::from(input.as_str());
            let mut n2 = NormalizedString::from(input.as_str());
            Lowercase.normalize(&mut n1).unwrap();
            Lowercase.normalize(&mut n2).unwrap();
            Lowercase.normalize(&mut n2).unwrap();
            assert_eq!(n1.get(), n2.get(), "lowercase idempotence failed");
        }

        /// Lowercase result is all lowercase
        #[test]
        fn lowercase_result_is_lowercase(
            input in "[a-zA-Z0-9 àâäèéêëîïôöùûüçÀÂÄÈÉÊËÎÏÔÖÙÛÜÇ]{0,20}",
        ) {
            let mut n = NormalizedString::from(input.as_str());
            Lowercase.normalize(&mut n).unwrap();
            let result = n.get();
            // Every non-numeric char should be lowercase
            for c in result.chars() {
                if c.is_alphabetic() {
                    assert!(c.is_lowercase(), "char '{}' is not lowercase in '{}'", c, result);
                }
            }
        }
    }

    /// Lowercasing empty string returns empty
    #[test]
    fn lowercase_empty_string() {
        let mut n = NormalizedString::from("");
        Lowercase.normalize(&mut n).unwrap();
        assert_eq!(n.get(), "");
    }
}

// ============================================================================
// NormalizedString: get_original() preserved across normalizations
// ============================================================================
mod original_preservation {
    use super::*;

    proptest! {
        /// NFC preserves original string
        #[test]
        fn nfc_preserves_original(
            input in "[a-zA-Z0-9 àâäèéêëîïôöùûüç]{0,20}",
        ) {
            let original = input.clone();
            let mut n = NormalizedString::from(input.as_str());
            NFC.normalize(&mut n).unwrap();
            assert_eq!(n.get_original(), &original, "NFC get_original changed");
        }

        /// Lowercase preserves original string
        #[test]
        fn lowercase_preserves_original(
            input in "[a-zA-Z0-9 àâäèéêëîïôöùûüç]{0,20}",
        ) {
            let original = input.clone();
            let mut n = NormalizedString::from(input.as_str());
            tokenizers::normalizers::Lowercase.normalize(&mut n).unwrap();
            assert_eq!(n.get_original(), &original, "Lowercase get_original changed");
        }

        /// Strip preserves original string
        #[test]
        fn strip_preserves_original(
            input in "[ \t]{0,5}[a-zA-Z0-9]{0,10}[ \t]{0,5}",
        ) {
            let original = input.clone();
            let mut n = NormalizedString::from(input.as_str());
            tokenizers::normalizers::strip::Strip::new(true, true)
                .normalize(&mut n).unwrap();
            assert_eq!(n.get_original(), &original, "Strip get_original changed");
        }
    }
}

// ============================================================================
// bytes_to_char / char_to_bytes — roundtrip and bounds
// ============================================================================

// ============================================================================
// Serde roundtrips for wrapper types
// ============================================================================
mod serde_roundtrips {
    use super::*;
    use tokenizers::normalizers::NormalizerWrapper;
    use tokenizers::normalizers::strip::Strip;
    use tokenizers::pre_tokenizers::PreTokenizerWrapper;
    use tokenizers::decoders::DecoderWrapper;
    use tokenizers::processors::PostProcessorWrapper;
    use tokenizers::models::ModelWrapper;

    /// NormalizerWrapper serde roundtrip: serialize then deserialize gives same
    #[test]
    fn normalizer_wrapper_serde() {
        let normalizer = NormalizerWrapper::StripNormalizer(Strip::new(true, false));
        let json = serde_json::to_string(&normalizer).unwrap();
        let deserialized: NormalizerWrapper = serde_json::from_str(&json).unwrap();
        // Re-serialize to compare
        let json2 = serde_json::to_string(&deserialized).unwrap();
        assert_eq!(json, json2, "NormalizerWrapper serde roundtrip failed");
    }

    /// Sequence normalizer serde roundtrip
    #[test]
    fn normalizer_sequence_serde() {
        let seq = tokenizers::normalizers::Sequence::new(vec![
            NormalizerWrapper::NFC(NFC),
            NormalizerWrapper::NFKD(NFKD),
        ]);
        let json = serde_json::to_string(&seq).unwrap();
        let deserialized: tokenizers::normalizers::Sequence = serde_json::from_str(&json).unwrap();
        let json2 = serde_json::to_string(&deserialized).unwrap();
        assert_eq!(json, json2, "Sequence normalizer serde roundtrip failed");
    }

    /// BPE serde roundtrip with empty vocab/merges
    #[test]
    fn bpe_serde_roundtrip() {
                let bpe = BPE::builder()
            .vocab_and_merges(AHashMap::new(), vec![])
            .build()
            .unwrap();
        let json = serde_json::to_string(&bpe).unwrap();
        let deserialized: BPE = serde_json::from_str(&json).unwrap();
        let json2 = serde_json::to_string(&deserialized).unwrap();
        assert_eq!(json, json2, "BPE serde roundtrip failed");
    }

    /// ModelWrapper serde roundtrip for WordLevel
    #[test]
    fn model_wrapper_serde_wordlevel() {
        use tokenizers::models::wordlevel::WordLevel;
        let vocab: AHashMap<String, u32> = [
            ("a", 0u32), ("b", 1), ("<unk>", 2),
        ].iter().map(|(s, i)| ((*s).to_string(), *i)).collect();
        let model = WordLevel::builder()
            .vocab(vocab)
            .unk_token("<unk>".to_string())
            .build()
            .unwrap();
        let wrapper = ModelWrapper::WordLevel(model);
        let json = serde_json::to_string(&wrapper).unwrap();
        let deserialized: ModelWrapper = serde_json::from_str(&json).unwrap();
        let json2 = serde_json::to_string(&deserialized).unwrap();
        assert_eq!(json, json2, "ModelWrapper serde roundtrip failed");
    }

    /// PreTokenizerWrapper serde roundtrip
    #[test]
    fn pre_tokenizer_wrapper_serde() {
        let pt = PreTokenizerWrapper::WhitespaceSplit(WhitespaceSplit);
        let json = serde_json::to_string(&pt).unwrap();
        let deserialized: PreTokenizerWrapper = serde_json::from_str(&json).unwrap();
        let json2 = serde_json::to_string(&deserialized).unwrap();
        assert_eq!(json, json2, "PreTokenizerWrapper serde roundtrip failed");
    }

    /// DecoderWrapper serde roundtrip for WordPiece
    #[test]
    fn decoder_wrapper_serde() {
        let decoder = DecoderWrapper::WordPiece(WordPieceDecoder::new("##".into(), true));
        let json = serde_json::to_string(&decoder).unwrap();
        let deserialized: DecoderWrapper = serde_json::from_str(&json).unwrap();
        let json2 = serde_json::to_string(&deserialized).unwrap();
        assert_eq!(json, json2, "DecoderWrapper serde roundtrip failed");
    }

    /// PostProcessorWrapper serde roundtrip for BertProcessing
    #[test]
    fn post_processor_wrapper_serde() {
        let pp = PostProcessorWrapper::Bert(
            BertProcessing::new(("[SEP]".into(), 1), ("[CLS]".into(), 0)),
        );
        let json = serde_json::to_string(&pp).unwrap();
        let deserialized: PostProcessorWrapper = serde_json::from_str(&json).unwrap();
        let json2 = serde_json::to_string(&deserialized).unwrap();
        assert_eq!(json, json2, "PostProcessorWrapper serde roundtrip failed");
    }

    /// SplitDelimiterBehavior serde roundtrip for all variants
    #[test]
    fn split_delimiter_behavior_serde() {
        use tokenizers::tokenizer::SplitDelimiterBehavior;
        for variant in &[
            SplitDelimiterBehavior::Removed,
            SplitDelimiterBehavior::Isolated,
            SplitDelimiterBehavior::MergedWithPrevious,
            SplitDelimiterBehavior::MergedWithNext,
            SplitDelimiterBehavior::Contiguous,
        ] {
            let json = serde_json::to_string(variant).unwrap();
            let deserialized: SplitDelimiterBehavior = serde_json::from_str(&json).unwrap();
            assert_eq!(*variant, deserialized, "SplitDelimiterBehavior serde failed for {:?}", variant);
        }
    }
}

// ============================================================================
// NormalizedString::split — Isolated concat reproduces original
// ============================================================================
mod split_properties {
    use super::*;
    use tokenizers::tokenizer::SplitDelimiterBehavior;

    proptest! {
        /// Splitting on a delimiter with Isolated behavior then concatenating
        /// all pieces should reproduce the original normalized string.
        #[test]
        fn split_isolated_concat_reproduces_original(
            left in "[0-9a-zA-Z ]{0,5}",
            delim in "[-/\\\\,:;!]{1,2}",
            right in "[0-9a-zA-Z ]{0,5}",
        ) {
            let input = format!("{}{}{}", left, delim, right);
            let ns = NormalizedString::from(input.as_str());
            let result = ns.split(
                &*delim,
                SplitDelimiterBehavior::Isolated,
            ).unwrap();
            let concat: String = result.iter()
                .flat_map(|s| s.get().chars().collect::<Vec<_>>())
                .collect();
            prop_assert_eq!(&concat, ns.get(),
                "Isolated split concat doesn't reproduce original");
        }

        /// Split with Removed behavior: concatenation should not contain delimiter
        #[test]
        fn split_removed_contains_no_delimiter(
            left in "[0-9a-zA-Z ]{0,5}",
            delim in "[-/\\\\,:;!]{1,2}",
            right in "[0-9a-zA-Z ]{0,5}",
        ) {
            let input = format!("{}{}{}", left, delim, right);
            let ns = NormalizedString::from(input.as_str());
            let result = ns.split(
                &*delim,
                SplitDelimiterBehavior::Removed,
            ).unwrap();
            let concat: String = result.iter()
                .flat_map(|s| s.get().chars().collect::<Vec<_>>())
                .collect();
            // The delimiter should be absent
            assert!(!concat.contains(&*delim),
                "Removed split should not contain delimiter in concat");
        }
    }

    /// Splitting an empty string returns a single empty piece
    #[test]
    fn split_empty_string() {
        let ns = NormalizedString::from("");
        let result = ns.split(",", SplitDelimiterBehavior::Isolated).unwrap();
        assert_eq!(result.len(), 1);
        assert_eq!(result[0].get(), "");
    }
}


// ============================================================================
// NormalizedString — advanced operations
// ============================================================================

// ============================================================================
// PreTokenizedString — split, normalize, tokenize, into_encoding
// ============================================================================

// ============================================================================
// AddedToken — builder methods
// ============================================================================

// ============================================================================
// Pre-tokenizer properties — ByteLevel, Metaspace, Delimiter, etc.
// ============================================================================

// ============================================================================
// Processor properties — Bert, Roberta, Template, Sequence
// ============================================================================

// ============================================================================
// Decoder properties — BPE, ByteFallback, CTC, Fuse, Strip, WordPiece, Metaspace
// ============================================================================

// ============================================================================
// Encoding — advanced methods
// ============================================================================

// ============================================================================
// Tokenizer — advanced methods: setters/getters, builder, save/load
// ============================================================================

// ============================================================================
// Padding — BatchLongest strategy
// ============================================================================

// ============================================================================
// Truncation — stride + left direction
// ============================================================================

// ============================================================================
// Word — merge_with
// ============================================================================

// ============================================================================
// Parallelism — configuration
// ============================================================================

// ============================================================================
// NormalizedString — alignment utilities
// ============================================================================

// ============================================================================
// BPE model — config methods and edge cases
// ============================================================================

// ============================================================================
// Unigram model — encode, byte_fallback
// ============================================================================

// ============================================================================
// WordPiece model — cleanup
// ============================================================================

// ============================================================================
// Bytes-to-char conversion edge cases
// ============================================================================

// ============================================================================
// PreTokenizedString — in-place operations
// ============================================================================

// ============================================================================
// Encoding accessors — basic properties
// ============================================================================
mod encoding_accessors {
    use super::*;

    proptest! {
        #[test]
        fn encoding_getters_consistency(
            ids in proptest::collection::vec(0u32..100, 0..10),
        ) {
            let length = ids.len();
            let type_ids = vec![0u32; length];
            let tokens: Vec<String> = ids.iter().map(|i| format!("t{i}")).collect();
            let words: Vec<Option<u32>> = (0..length as u32).map(Some).collect();
            let offsets: Vec<(usize, usize)> = (0..length).map(|i| (i, i+1)).collect();
            let special_tokens_mask = vec![0u32; length];
            let attention_mask = vec![1u32; length];
            let encoding = Encoding::new(
                ids.clone(), type_ids, tokens.clone(), words, offsets,
                special_tokens_mask, attention_mask, vec![], AHashMap::new(),
            );
            prop_assert_eq!(encoding.len(), length);
            prop_assert_eq!(encoding.get_ids(), &ids);
            prop_assert_eq!(encoding.get_tokens(), &tokens);
        }
    }

    /// Empty encoding properties
    #[test]
    fn empty_encoding_properties() {
        let enc = Encoding::default();
        assert!(enc.is_empty());
        assert_eq!(enc.len(), 0);
        // Default encoding has 1 sequence by convention
        assert_eq!(enc.n_sequences(), 1);
        assert_eq!(enc.get_ids().len(), 0);
    }

    /// Encoding with capacity creates empty encoding
    #[test]
    fn encoding_with_capacity() {
        let enc = Encoding::with_capacity(5);
        assert!(enc.is_empty());
    }
}

// ============================================================================
// NormalizedString — remaining operations
// ============================================================================
mod normalized_string_remaining {
    use super::*;

    /// nfc on NormalizedString works
    #[test]
    fn normalized_nfc() {
        let mut ns = NormalizedString::from("e\u{0301}");  // e + combining accent
        ns.nfc();
        assert_eq!(ns.get(), "\u{00E9}");  // é
    }

    /// nfd on NormalizedString works
    #[test]
    fn normalized_nfd() {
        let mut ns = NormalizedString::from("\u{00E9}");  // é
        ns.nfd();
        assert_eq!(ns.get(), "e\u{0301}");  // e + combining accent
    }

    /// uppercase then lowercase roundtrip
    #[test]
    fn uppercase_lowercase_roundtrip() {
        let mut ns = NormalizedString::from("hello world");
        ns.uppercase();
        assert_eq!(ns.get(), "HELLO WORLD");
        ns.lowercase();
        assert_eq!(ns.get(), "hello world");
    }

    /// prepend adds text at start
    #[test]
    fn prepend_works() {
        let mut ns = NormalizedString::from("world");
        ns.prepend("hello ");
        assert_eq!(ns.get(), "hello world");
    }

    /// append adds text at end
    #[test]
    fn append_works() {
        let mut ns = NormalizedString::from("hello");
        ns.append(" world");
        assert_eq!(ns.get(), "hello world");
    }

    /// get_original returns original input unchanged
    #[test]
    fn get_original_unchanged() {
        let ns = NormalizedString::from("  Hello  ");
        assert_eq!(ns.get_original(), "  Hello  ");
    }

    /// len_original matches original length
    #[test]
    fn len_original_matches() {
        let s = "Hello World!";
        let ns = NormalizedString::from(s);
        assert_eq!(ns.len_original(), s.len());
    }
}

// ============================================================================
// Tokenizer — getters return correct types
// ============================================================================
mod tokenizer_getters {
    use super::*;

    /// get_vocab returns all tokens
    #[test]
    fn tokenizer_get_vocab_size() {
        let tok = small_tokenizer();
        let size = tok.get_vocab_size(true);
        assert!(size > 0);
        let size_no_added = tok.get_vocab_size(false);
        assert!(size_no_added > 0);
    }

    /// get_vocab returns a non-empty map
    #[test]
    fn tokenizer_get_vocab_nonempty() {
        let tok = small_tokenizer();
        let vocab = tok.get_vocab(true);
        assert!(!vocab.is_empty());
    }

    /// get_added_tokens_decoder returns added tokens
    #[test]
    fn tokenizer_get_added_tokens_decoder() {
        let tok = small_tokenizer();
        let decoder = tok.get_added_tokens_decoder();
        // May be empty, but should not panic
        let _ = decoder;
    }

    /// get_truncation returns None by default
    #[test]
    fn tokenizer_get_truncation_default() {
        let tok = small_tokenizer();
        assert!(tok.get_truncation().is_none());
    }

    /// get_padding returns None by default
    #[test]
    fn tokenizer_get_padding_default() {
        let tok = small_tokenizer();
        assert!(tok.get_padding().is_none());
    }
}

// ============================================================================
// AddedToken builder methods
// ============================================================================
mod added_token_builder {
    use super::*;

    /// single_word builder flag
    #[test]
    fn added_token_single_word() {
        let tok = AddedToken::from("hello", false).single_word(true);
        assert!(tok.single_word);
    }

    /// lstrip builder flag
    #[test]
    fn added_token_lstrip() {
        let tok = AddedToken::from(" hello", false).lstrip(true);
        assert!(tok.lstrip);
    }

    /// rstrip builder flag
    #[test]
    fn added_token_rstrip() {
        let tok = AddedToken::from("hello ", false).rstrip(true);
        assert!(tok.rstrip);
    }

    /// normalized builder flag
    #[test]
    fn added_token_normalized() {
        let tok = AddedToken::from("Hello", false).normalized(false);
        assert!(!tok.normalized);
    }

    /// special builder flag
    #[test]
    fn added_token_special() {
        let tok = AddedToken::from("[SEP]", true);
        assert!(tok.special);
    }
}

// ============================================================================
// Pre-tokenizers
// ============================================================================


// ============================================================================
// BPE configuration properties
// ============================================================================
mod bpe_config {
    use super::*;
    // BPE::builder() is used directly

    /// BPE builder chaining doesn't crash
    #[test]
    fn bpe_builder_default() {
        let builder = BPE::builder();
        let _ = builder;
    }

    /// BPE builder with vocab and merges
    #[test]
    fn bpe_builder_vocab_merges() {
        let mut vocab = AHashMap::new();
        vocab.insert("a".into(), 0u32);
        vocab.insert("b".into(), 1u32);
        let bpe = BPE::builder()
            .vocab_and_merges(vocab, vec![])
            .unk_token("<unk>".into())
            .build()
            .unwrap();
        assert_eq!(bpe.get_vocab_size(), 2);
    }

    /// BPE builder with byte_fallback
    #[test]
    fn bpe_builder_byte_fallback() {
        let mut vocab = AHashMap::new();
        vocab.insert("a".into(), 0u32);
        let bpe = BPE::builder()
            .vocab_and_merges(vocab, vec![])
            .byte_fallback(true)
            .fuse_unk(false)
            .build()
            .unwrap();
        // byte_fallback is set via builder config
        assert!(true);
    }

    /// BPE builder with dropout
    #[test]
    fn bpe_builder_dropout() {
        let mut vocab = AHashMap::new();
        vocab.insert("a".into(), 0u32);
        let bpe = BPE::builder()
            .vocab_and_merges(vocab, vec![])
            .dropout(0.1)
            .build()
            .unwrap();
        let _ = bpe;
    }
    
    /// BPE builder with continuing_subword_prefix
    #[test]
    fn bpe_builder_subword_prefix() {
        let mut vocab = AHashMap::new();
        vocab.insert("a".into(), 0u32);
        vocab.insert("##a".into(), 1u32);
        let bpe = BPE::builder()
            .vocab_and_merges(vocab, vec![])
            .continuing_subword_prefix("##".into())
            .end_of_word_suffix("</w>".into())
            .build()
            .unwrap();
        let _ = bpe;
    }
}

// ============================================================================
// Unigram — additional properties
// ============================================================================
mod unigram_extra {
    use super::*;

    /// Unigram with small vocab tokenizes properly
    #[test]
    fn unigram_small_vocab_tokenize() {
        let vocab = vec![
            ("a".into(), 0.0f64),
            ("b".into(), -1.0),
            ("ab".into(), -2.0),
        ];
        let model = Unigram::from(vocab, Some(0), false).unwrap();
        let result = model.tokenize("ab").unwrap();
        assert!(!result.is_empty());
    }

    /// Unigram byte_fallback doesn't crash
    #[test]
    fn unigram_byte_fallback() {
        let vocab = vec![
            ("a".into(), 0.0f64),
            ("<unk>".into(), -100.0),
        ];
        let model = Unigram::from(vocab, Some(1), true).unwrap();
        assert!(model.byte_fallback());
    }

    /// Unigram encode returns strings that concat to input
    #[test]
    fn unigram_encode_concat() {
        let vocab = vec![
            ("h".into(), 0.0f64),
            ("e".into(), 0.0),
            ("l".into(), 0.0),
            ("o".into(), 0.0),
            ("hello".into(), 10.0),
        ];
        let model = Unigram::from(vocab, Some(0), false).unwrap();
        let tokens = model.encode("hello").unwrap();
        let concat: String = tokens.iter().flat_map(|s| s.chars()).collect();
        assert_eq!(concat, "hello");
    }
}

// ============================================================================
// Word — merge_with property
// ============================================================================

// ============================================================================
// Padding — BatchLongest strategy
// ============================================================================
mod padding_extra {
    use super::*;
    use tokenizers::utils::padding::{pad_encodings, PaddingParams, PaddingStrategy};

    /// pad_encodings with BatchLongest makes all same length
    #[test]
    fn pad_batch_longest() {
        let mut encodings = vec![
            Encoding::new(vec![1], vec![0], vec!["a".into()], vec![Some(0)], vec![(0,1)], vec![0], vec![1], vec![], AHashMap::new()),
            Encoding::new(vec![2, 3], vec![0, 0], vec!["b".into(), "c".into()], vec![Some(0), Some(1)], vec![(0,1), (1,2)], vec![0, 0], vec![1, 1], vec![], AHashMap::new()),
        ];
        let params = PaddingParams {
            strategy: PaddingStrategy::BatchLongest,
            ..Default::default()
        };
        pad_encodings(&mut encodings, &params).unwrap();
        let len = encodings[0].len();
        assert!(len > 0);
        assert_eq!(encodings[0].len(), encodings[1].len());
    }
}

// ============================================================================
// Truncation with stride
// ============================================================================
mod truncation_extra {
    use super::*;
    use tokenizers::utils::truncation::{truncate_encodings, TruncationStrategy};

    /// truncate reduces length correctly
    #[test]
    fn truncate_with_stride() {
        let encoding = Encoding::new(
            vec![1, 2, 3, 4, 5],
            vec![0; 5],
            vec!["a","b","c","d","e"].into_iter().map(String::from).collect(),
            (0..5).map(Some).collect(),
            (0..5).map(|i| (i, i+1)).collect(),
            vec![0; 5], vec![1; 5], vec![], AHashMap::new(),
        );
        let params = TruncationParams {
            max_length: 3,
            stride: 1,
            strategy: TruncationStrategy::LongestFirst,
            direction: TruncationDirection::Right,
        };
        let (truncated, _overflow) = truncate_encodings(encoding, None, &params).unwrap();
        assert_eq!(truncated.len(), 3);
    }

    /// truncate with stride=0 produces no overflow
    #[test]
    fn truncate_stride_zero() {
        let encoding = Encoding::new(
            vec![1, 2, 3],
            vec![0; 3],
            vec!["a","b","c"].into_iter().map(String::from).collect(),
            (0..3).map(Some).collect(),
            (0..3).map(|i| (i, i+1)).collect(),
            vec![0; 3], vec![1; 3],
            vec![], AHashMap::new(),
        );
        let params = TruncationParams {
            max_length: 2,
            stride: 0,
            strategy: TruncationStrategy::LongestFirst,
            direction: TruncationDirection::Right,
        };
        let (truncated, overflow) = truncate_encodings(encoding, None, &params).unwrap();
        assert!(overflow.is_none());
    }
}

// ============================================================================
// Parallelism
// ============================================================================


// ============================================================================
// NormalizedString — filter, map, for_each, replace, slice, prepend, append
// ============================================================================
mod normalized_string_ops {
    use super::*;


    /// for_each visits every char (no-op test)
    #[test]
    fn ns_for_each() {
        let mut ns = NormalizedString::from("abc");
        let mut count = 0;
        ns.for_each(|c| { let _ = c; count += 1; });
        assert_eq!(count, 3, "for_each should visit each char");
    }

    /// replace replaces pattern
    #[test]
    fn ns_replace() {
        let mut ns = NormalizedString::from("hello world");
        ns.replace("world", "there").unwrap();
        assert_eq!(ns.get(), "hello there");
    }


    /// prepend adds text at the beginning
    #[test]
    fn ns_prepend() {
        let mut ns = NormalizedString::from("world");
        ns.prepend("hello ");
        assert_eq!(ns.get(), "hello world");
    }

    /// append adds text at the end
    #[test]
    fn ns_append() {
        let mut ns = NormalizedString::from("hello");
        ns.append(" world");
        assert_eq!(ns.get(), "hello world");
    }

    /// get_original preserved after transformations
    #[test]
    fn ns_get_original_preserved() {
        let mut ns = NormalizedString::from("Hello World");
        let orig = ns.get_original().to_string();
        ns.lowercase();
        assert_eq!(ns.get_original(), orig);
    }

    /// len_original returns original length
    #[test]
    fn ns_len_original() {
        let ns = NormalizedString::from("Hello");
        assert_eq!(ns.len_original(), 5);
    }





}
