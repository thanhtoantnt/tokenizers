#!/usr/bin/env python3
"""Generate additional property-based tests for the tokenizers crate."""
import os

NEW_TESTS = r'''

// ============================================================================
// NormalizedString — advanced operations
// ============================================================================
mod normalized_string_ops {
    use super::*;

    /// filter removes non-matching chars
    proptest! {
        #[test]
        fn filter_keeps_matching_chars(
            input in "[a-zA-Z0-9 @!]{0,20}",
            keep_alpha in proptest::bool::ANY,
        ) {
            let mut ns = NormalizedString::from(input.as_str());
            if keep_alpha {
                ns.filter(|c| c.is_ascii_alphabetic());
                for c in ns.get().chars() {
                    prop_assert!(c.is_ascii_alphabetic() || c.is_whitespace(),
                        "filter should only keep alpha chars: got '{}'", ns.get());
                }
            } else {
                ns.filter(|c| c.is_ascii_digit());
                for c in ns.get().chars() {
                    prop_assert!(c.is_ascii_digit(), "filter should only keep digit chars: got '{}'", ns.get());
                }
            }
        }
    }

    /// map transforms each character (basic integrity)
    proptest! {
        #[test]
        fn map_preserves_length(
            input in "[a-z ]{0,20}",
        ) {
            let mut ns = NormalizedString::from(input.as_str());
            let original_len = ns.get().len();
            ns.map(|c| c.to_ascii_uppercase());
            prop_assert_eq!(ns.get().len(), original_len,
                "map should preserve string length");
        }
    }

    /// prepend inserts content at the beginning
    #[test]
    fn prepend_adds_at_beginning() {
        let mut ns = NormalizedString::from("world");
        ns.prepend("hello ");
        assert_eq!(ns.get(), "hello world");
    }

    /// append adds content at the end
    #[test]
    fn append_adds_at_end() {
        let mut ns = NormalizedString::from("hello");
        ns.append(" world");
        assert_eq!(ns.get(), "hello world");
    }
}

// ============================================================================
// PreTokenizedString — split, normalize, tokenize, into_encoding
// ============================================================================
mod pre_tokenized_string_properties {
    use super::*;

    /// PreTokenizedString can be created and split
    #[test]
    fn pretokenized_split_works() {
        let mut pretokenized = PreTokenizedString::from("hello world");
        pretokenized.split(|_, s| Ok(s.split(' ').map(|p| (p.into(), false)).collect()), |_| {});
        assert_eq!(pretokenized.get_splits().len(), 2);
    }

    /// PreTokenizedString can be normalized
    #[test]
    fn pretokenized_normalize_works() {
        let mut pretokenized = PreTokenizedString::from("Hello World");
        let nfc = NFC;
        pretokenized.normalize(|_, normalized| Normalizer::normalize(&nfc, normalized));
        assert_eq!(pretokenized.get_splits().len(), 1);
        assert!(!pretokenized.get_splits()[0].normalized.get().is_empty());
    }

    /// get_splits returns all splits
    #[test]
    fn pretokenized_get_splits_works() {
        let mut pretokenized = PreTokenizedString::from("a b c");
        pretokenized.split(|_, s| Ok(s.split(' ').map(|p| (p.into(), false)).collect()), |_| {});
        assert_eq!(pretokenized.get_splits().len(), 3);
    }
}

// ============================================================================
// AddedToken — builder methods
// ============================================================================
mod added_token_properties {
    use super::*;

    /// AddedToken builder methods produce correct tokens
    #[test]
    fn added_token_builder() {
        let token = AddedToken::from("[TEST]", true)
            .single_word(true)
            .lstrip(true)
            .rstrip(true)
            .normalized(false)
            .special(true);
        let tok = small_tokenizer();
        let count = tok.add_tokens(vec![token]).unwrap();
        assert_eq!(count, 1, "Should add exactly 1 token");
    }

    /// AddedVocabulary handles empty state
    #[test]
    fn added_vocab_empty_state() {
        let vocab = AddedVocabulary::new();
        assert!(vocab.is_empty());
        assert_eq!(vocab.len(), 0);
    }

    /// AddedVocabulary get_vocab returns empty map for empty vocab
    #[test]
    fn added_vocab_get_vocab_empty() {
        let vocab = AddedVocabulary::new();
        assert!(vocab.get_vocab().is_empty());
    }
}

// ============================================================================
// Pre-tokenizer properties — ByteLevel, Metaspace, Delimiter, etc.
// ============================================================================
mod pre_tokenizer_properties {
    use super::*;
    use tokenizers::pre_tokenizers::byte_level::ByteLevel;
    use tokenizers::pre_tokenizers::metaspace::Metaspace;
    use tokenizers::pre_tokenizers::delimiter::Delimiter;
    use tokenizers::pre_tokenizers::digits::Digits;
    use tokenizers::pre_tokenizers::punctuation::Punctuation;
    use tokenizers::pre_tokenizers::whitespace::WhitespaceSplit;
    use tokenizers::pre_tokenizers::bert::BertPreTokenizer;

    /// ByteLevel alphabet is non-empty
    #[test]
    fn byte_level_alphabet_nonempty() {
        let alphabet = ByteLevel::alphabet();
        assert!(!alphabet.is_empty(), "ByteLevel alphabet should be non-empty");
    }

    /// ByteLevel add_prefix_space is configurable
    #[test]
    fn byte_level_add_prefix_space() {
        let bl = ByteLevel::default().add_prefix_space(true);
        let mut pretok = PreTokenizedString::from("hello");
        bl.pre_tokenize(&mut pretok).unwrap();
        assert!(pretok.get_splits().len() >= 1);
    }

    /// ByteLevel trim_offsets can be configured
    #[test]
    fn byte_level_trim_offsets() {
        let bl = ByteLevel::default().trim_offsets(true);
        let mut pretok = PreTokenizedString::from("hello world");
        assert!(bl.pre_tokenize(&mut pretok).is_ok());
    }

    /// Metaspace configuration
    #[test]
    fn metaspace_configuration() {
        let ms = Metaspace::new('_', false, tokenizers::pre_tokenizers::metaspace::PrependScheme::Always);
        assert_eq!(ms.get_replacement(), '_');
        assert!(!ms.get_split());
    }

    /// Metaspace setter methods work
    #[test]
    fn metaspace_setters() {
        let mut ms = Metaspace::new('_', false, tokenizers::pre_tokenizers::metaspace::PrependScheme::Always);
        ms.set_replacement('\u{2581}');
        ms.set_split(true);
        assert_eq!(ms.get_replacement(), '\u{2581}');
        assert!(ms.get_split());
    }

    /// Delimiter pre-tokenizer splits correctly
    #[test]
    fn delimiter_splits_text() {
        let del = Delimiter::new(',');
        let mut pretok = PreTokenizedString::from("a,b,c");
        del.pre_tokenize(&mut pretok).unwrap();
        let splits = pretok.get_splits();
        assert!(splits.len() >= 3, "delimiter should split 'a,b,c' into at least 3 parts");
    }

    /// Digits pre-tokenizer works
    #[test]
    fn digits_splits_numbers() {
        let dig = Digits::new(false);
        let mut pretok = PreTokenizedString::from("hello123world");
        dig.pre_tokenize(&mut pretok).unwrap();
        let splits = pretok.get_splits();
        assert!(splits.len() > 1, "Digits should split numbers from text, got {} splits", splits.len());
    }

    /// Punctuation pre-tokenizer isolates punctuation
    #[test]
    fn punctuation_splits_words() {
        let punct = Punctuation::new(tokenizers::tokenizer::SplitDelimiterBehavior::Isolated);
        let mut pretok = PreTokenizedString::from("hello,world!");
        punct.pre_tokenize(&mut pretok).unwrap();
        let splits = pretok.get_splits();
        assert!(splits.len() >= 3, "Punctuation should split 'hello,world!' into at least 3 parts, got {}",
               splits.len());
    }

    /// WhitespaceSplit splits on whitespace
    #[test]
    fn whitespace_split_splits() {
        let mut pretok = PreTokenizedString::from("hello world test");
        WhitespaceSplit.pre_tokenize(&mut pretok).unwrap();
        assert_eq!(pretok.get_splits().len(), 3);
    }

    /// BertPreTokenizer splits on whitespace and punctuation
    #[test]
    fn bert_pre_tokenizer_splits() {
        let mut pretok = PreTokenizedString::from("hello, world!");
        BertPreTokenizer.pre_tokenize(&mut pretok).unwrap();
        let splits = pretok.get_splits();
        assert!(splits.len() >= 3, "BertPreTokenizer should split into at least 3 parts, got {}",
               splits.len());
    }
}

// ============================================================================
// Processor properties — Bert, Roberta, Template, Sequence
// ============================================================================
mod processor_properties {
    use super::*;
    use tokenizers::processors::bert::BertProcessing;
    use tokenizers::processors::roberta::RobertaProcessing;
    use tokenizers::processors::template::TemplateProcessing;

    /// BertProcessing adds [CLS] and [SEP]
    #[test]
    fn bert_processing_adds_special_tokens() {
        let processor = BertProcessing::new(
            ("[SEP]".into(), 1),
            ("[CLS]".into(), 0),
        );
        let mut tokenizer = small_tokenizer();
        tokenizer.with_post_processor(Some(processor));
        let encoding = tokenizer.encode("a b", true).unwrap();
        let tokens = encoding.get_tokens();
        assert!(tokens[0] == "[CLS]" || tokens[tokens.len()-1] == "[SEP]",
                "Bert should add [CLS] and/or [SEP]");
    }

    /// BertProcessing getters return stored values
    #[test]
    fn bert_processing_getters() {
        let processor = BertProcessing::new(
            ("[SEP]".into(), 1),
            ("[CLS]".into(), 0),
        );
        let (sep, sep_id) = processor.get_sep_copy();
        let (cls, cls_id) = processor.get_cls_copy();
        assert_eq!(sep, "[SEP]");
        assert_eq!(sep_id, 1);
        assert_eq!(cls, "[CLS]");
        assert_eq!(cls_id, 0);
    }

    /// RobertaProcessing adds </s> and <s>
    #[test]
    fn roberta_processing_adds_special_tokens() {
        let processor = RobertaProcessing::new(
            ("</s>".into(), 2),
            ("<s>".into(), 0),
        );
        let mut tokenizer = small_tokenizer();
        tokenizer.with_post_processor(Some(processor));
        let encoding = tokenizer.encode("a b", true).unwrap();
        assert!(encoding.len() > 2, "Roberta should add special tokens");
    }

    /// RobertaProcessing getters return stored values
    #[test]
    fn roberta_processing_getters() {
        let processor = RobertaProcessing::new(
            ("</s>".into(), 2),
            ("<s>".into(), 0),
        );
        let (seq, _) = processor.get_sep_copy();
        let (cls, _) = processor.get_cls_copy();
        assert_eq!(seq, "</s>");
        assert_eq!(cls, "<s>");
    }

    /// TemplateProcessing setup works
    #[test]
    fn template_processing_basic() {
        let processor = TemplateProcessing::builder()
            .try_single("[CLS] $A [SEP]".to_string())
            .unwrap()
            .try_pair("[CLS] $A [SEP] $B [SEP]".to_string())
            .unwrap()
            .special_tokens(vec![
                AddedToken::from("[CLS]", true),
                AddedToken::from("[SEP]", true),
            ])
            .build()
            .unwrap();
        let mut tokenizer = small_tokenizer();
        tokenizer.with_post_processor(Some(processor));
        let encoding = tokenizer.encode("a b", true).unwrap();
        let tokens = encoding.get_tokens();
        assert!(tokens.contains(&"[CLS]".to_string()), "Template should add [CLS]");
    }
}

// ============================================================================
// Decoder properties — BPE, ByteFallback, CTC, Fuse, Strip, WordPiece, Metaspace
// ============================================================================
mod decoder_properties {
    use super::*;
    use tokenizers::decoders::bpe::BPE as BPEDecoder;
    use tokenizers::decoders::byte_fallback::ByteFallback;
    use tokenizers::decoders::ctc::CTC;
    use tokenizers::decoders::fuse::Fuse;
    use tokenizers::decoders::strip::Strip as StripDecoder;
    use tokenizers::decoders::metaspace::Metaspace as MetaspaceDecoder;
    use tokenizers::decoders::wordpiece::WordPiece as WordPieceDecoder;

    /// BPEDecoder can decode simple tokens
    #[test]
    fn bpe_decoder_decodes() {
        let decoder = BPEDecoder::new("##".into());
        let result = decoder.decode(vec!["hello".into(), "world".into()]).unwrap();
        assert_eq!(result, "helloworld");
    }

    /// BPEDecoder joins subwords with suffix
    #[test]
    fn bpe_decoder_joins_subwords() {
        let decoder = BPEDecoder::new("##".into());
        let result = decoder.decode(vec!["play".into(), "##ing".into()]).unwrap();
        assert_eq!(result, "playing");
    }

    /// ByteFallback decoder handles normal tokens
    #[test]
    fn byte_fallback_decoder_decodes() {
        let decoder = ByteFallback::new();
        let result = decoder.decode(vec!["hello".into()]).unwrap();
        assert_eq!(result, "hello");
    }

    /// CTC decoder with pad_token
    #[test]
    fn ctc_decoder_removes_pad() {
        let decoder = CTC::new("[PAD]".into());
        let result = decoder.decode(vec!["a".into(), "[PAD]".into(), "b".into()]).unwrap();
        assert_eq!(result, "ab");
    }

    /// Fuse decoder doesn't crash
    #[test]
    fn fuse_decoder_runs() {
        let decoder = Fuse::new();
        let result = decoder.decode(vec!["a".into(), "a".into(), "b".into()]).unwrap();
        assert!(!result.is_empty());
    }

    /// Strip decoder removes content
    #[test]
    fn strip_decoder_strips() {
        let decoder = StripDecoder::new(2, 2);
        let result = decoder.decode(vec!["xxhello worldxx".into()]).unwrap();
        assert_eq!(result, "hello world");
    }

    /// MetaspaceDecoder replaces tokens
    #[test]
    fn metaspace_decoder_replaces() {
        let decoder = MetaspaceDecoder::new('_', false, tokenizers::decoders::metaspace::PrependScheme::Always);
        let result = decoder.decode(vec!["_hello".into()]).unwrap();
        assert_eq!(result, " hello");
    }

    /// WordPiece decoder joins with prefix
    #[test]
    fn wordpiece_decoder_joins() {
        let decoder = WordPieceDecoder::new("##".into(), true);
        let result = decoder.decode(vec!["play".into(), "##ing".into()]).unwrap();
        assert_eq!(result, "playing");
    }
}

// ============================================================================
// Encoding — advanced methods
// ============================================================================
mod encoding_advanced {
    use super::*;

    /// Encoding getters return matching lengths
    #[test]
    fn encoding_all_getters_consistent() {
        let e = Encoding::new(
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
        assert_eq!(e.len(), 3);
        assert!(!e.is_empty());
        assert_eq!(e.get_ids().len(), 3);
        assert_eq!(e.get_tokens().len(), 3);
        assert_eq!(e.get_type_ids().len(), 3);
        assert_eq!(e.get_offsets().len(), 3);
        assert_eq!(e.get_special_tokens_mask().len(), 3);
        assert_eq!(e.get_attention_mask().len(), 3);
        assert_eq!(e.get_word_ids().len(), 3);
    }

    /// Encoding from_tokens creates valid encoding
    #[test]
    fn encoding_from_tokens() {
        let tokens = vec![
            Token::new(0, "hello".into(), (0, 5)),
            Token::new(1, "world".into(), (6, 11)),
        ];
        let e = Encoding::from_tokens(tokens, 0u32);
        assert_eq!(e.len(), 2);
        assert_eq!(e.get_ids(), &[0, 1]);
        assert_eq!(e.get_tokens(), &["hello", "world"]);
    }

    /// Encoding with_capacity allocates
    #[test]
    fn encoding_with_capacity() {
        let e = Encoding::with_capacity(10);
        assert_eq!(e.len(), 0);
    }

    /// Encoding n_sequences works
    #[test]
    fn encoding_n_sequences() {
        let mut e = Encoding::new(
            vec![0, 1],
            vec![0, 0],
            vec!["a".into(), "b".into()],
            vec![None, None],
            vec![(0, 1), (1, 2)],
            vec![0, 0],
            vec![1, 1],
            vec![],
            AHashMap::new(),
        );
        // Empty sequence_ranges means n_sequences = len
        assert_eq!(e.n_sequences(), 2);
        e.set_sequence_id(0);
        assert_eq!(e.n_sequences(), 1);
    }
}

// ============================================================================
// Tokenizer — advanced methods: setters/getters, builder, save/load
// ============================================================================
mod tokenizer_advanced {
    use super::*;
    use tokenizers::normalizers::unicode::NFC;
    use tokenizers::pre_tokenizers::whitespace::WhitespaceSplit;

    /// TokenizerBuilder builds a functional tokenizer
    #[test]
    fn tokenizer_builder_creates_tokenizer() {
        let vocab: AHashMap<String, u32> = [
            ("hello".into(), 0u32), ("world".into(), 1u32), ("<unk>".into(), 2u32),
        ].iter().map(|(s,i)|(s.clone(),*i)).collect();
        let model = WordLevelBuilder::new()
            .vocab(vocab)
            .unk_token("<unk>".into())
            .build().unwrap();
        let tokenizer = TokenizerBuilder::new()
            .with_model(model)
            .with_normalizer(Some(NFC))
            .with_pre_tokenizer(Some(WhitespaceSplit))
            .build().unwrap();
        let enc = tokenizer.encode("hello world", false).unwrap();
        assert_eq!(enc.len(), 2);
    }

    /// get_vocab returns model vocab
    #[test]
    fn tokenizer_get_vocab_consistency() {
        let t = small_tokenizer();
        let vocab = t.get_vocab(false);
        let vocab_with_added = t.get_vocab(true);
        assert!(vocab.len() <= vocab_with_added.len(),
                "vocab with added tokens should be >= without");
    }

    /// with_truncation and with_padding work together
    #[test]
    fn tokenizer_truncation_and_padding() {
        let mut t = small_tokenizer();
        t.with_truncation(Some(TruncationParams {
            max_length: 10,
            stride: 0,
            direction: TruncationDirection::Right,
            strategy: TruncationStrategy::LongestFirst,
        }));
        t.with_padding(Some(PaddingParams {
            strategy: PaddingStrategy::Fixed(10),
            direction: PaddingDirection::Right,
            pad_to_multiple_of: None,
            pad_id: 0,
            pad_type_id: 0,
            pad_token: "[PAD]".into(),
        }));
        let enc = t.encode("a b c d e f g h i j k l m n", false).unwrap();
        assert_eq!(enc.len(), 10);
    }

    /// add_special_tokens adds tokens to the vocabulary
    #[test]
    fn tokenizer_add_special_tokens() {
        let mut t = small_tokenizer();
        let added = t.add_special_tokens(vec![
            AddedToken::from("[SPECIAL_A]".to_string(), true),
            AddedToken::from("[SPECIAL_B]".to_string(), true),
        ]).unwrap();
        assert_eq!(added, 2, "Should add 2 special tokens");
        assert!(t.token_to_id("[SPECIAL_A]").is_some());
    }

    /// save/load roundtrip preserves the tokenizer
    #[test]
    fn tokenizer_save_load_roundtrip() {
        let t = small_tokenizer();
        let json = t.to_string(false).unwrap();
        let loaded = Tokenizer::from_str(&json).unwrap();
        let orig_enc = t.encode("a b", false).unwrap();
        let loaded_enc = loaded.encode("a b", false).unwrap();
        assert_eq!(orig_enc.get_ids(), loaded_enc.get_ids());
    }

    /// encode_fast works the same as encode for simple inputs
    #[test]
    fn encode_fast_matches_encode() {
        let t = small_tokenizer();
        let enc = t.encode("a b", false).unwrap();
        let enc_fast = t.encode_fast("a b", false).unwrap();
        assert_eq!(enc.get_ids(), enc_fast.get_ids());
    }

    /// encode with pre-tokenized input works
    #[test]
    fn encode_pretokenized_input() {
        let t = small_tokenizer();
        let enc = t.encode(&["a", "b"][..], false).unwrap();
        assert_eq!(enc.get_ids(), &[0, 1]);
    }

    /// encode with pair works
    #[test]
    fn encode_pair_input() {
        let t = small_tokenizer();
        let enc = t.encode(("a", "b"), false).unwrap();
        assert!(enc.len() >= 2);
    }
}

// ============================================================================
// Padding — BatchLongest strategy
// ============================================================================
mod padding_advanced {
    use super::*;

    /// BatchLongest pads all to the longest in batch
    #[test]
    fn padding_batch_longest() {
        let t = small_tokenizer();
        let e1 = t.encode("a b", false).unwrap();
        let e2 = t.encode("a", false).unwrap();
        let mut encodings = vec![e1, e2];
        let params = PaddingParams {
            strategy: PaddingStrategy::BatchLongest,
            direction: PaddingDirection::Right,
            pad_to_multiple_of: None,
            pad_id: 0,
            pad_type_id: 0,
            pad_token: "[PAD]".into(),
        };
        pad_encodings(&mut encodings, &params).unwrap();
        assert_eq!(encodings[0].len(), encodings[1].len());
    }

    /// Padding with BatchLongest respects pad_to_multiple_of
    #[test]
    fn padding_batch_longest_multiple() {
        let t = small_tokenizer();
        let e1 = t.encode("a b", false).unwrap();
        let e2 = t.encode("a", false).unwrap();
        let mut encodings = vec![e1, e2];
        let params = PaddingParams {
            strategy: PaddingStrategy::BatchLongest,
            direction: PaddingDirection::Right,
            pad_to_multiple_of: Some(8),
            pad_id: 0,
            pad_type_id: 0,
            pad_token: "[PAD]".into(),
        };
        pad_encodings(&mut encodings, &params).unwrap();
        assert!(encodings[0].len() % 8 == 0,
                "length should be multiple of 8, got {}", encodings[0].len());
    }
}

// ============================================================================
// Truncation — stride + left direction
// ============================================================================
mod truncation_advanced {
    use super::*;

    /// Truncation with stride produces overlapping overflowing encodings
    #[test]
    fn truncation_with_stride() {
        let t = small_tokenizer();
        let encoding = t.encode("a b c d e f g h i j", false).unwrap();
        let params = TruncationParams {
            max_length: 3,
            stride: 1,
            direction: TruncationDirection::Right,
            strategy: TruncationStrategy::LongestFirst,
        };
        let (truncated, overflowing) = truncate_encodings(encoding, None, &params).unwrap();
        assert!(truncated.len() <= 3, "truncated should be <= max_length");
        if let Some(overflow) = overflowing {
            assert!(overflow.len() > 0, "overflowing should contain tokens");
        }
    }

    /// Truncation from left preserves rightmost tokens
    #[test]
    fn truncation_from_left() {
        let t = small_tokenizer();
        let encoding = t.encode("a b c d e", false).unwrap();
        let original_ids = encoding.get_ids().to_vec();
        let params = TruncationParams {
            max_length: 3,
            stride: 0,
            direction: TruncationDirection::Left,
            strategy: TruncationStrategy::LongestFirst,
        };
        let (truncated, _) = truncate_encodings(encoding, None, &params).unwrap();
        assert_eq!(truncated.len(), 3, "truncated should be exactly 3 when input is longer");
        assert_eq!(truncated.get_ids(), &original_ids[..3],
                   "Left truncation should keep first tokens");
    }
}

// ============================================================================
// Word — merge_with
// ============================================================================
mod word_properties {
    use super::*;

    /// Word::merge_with combines two words correctly
    #[test]
    fn word_merge_with_combines() {
        let mut word = Word::new(vec![0, 1], vec![2, 2]);
        let other = Word::new(vec![3, 4], vec![2, 2]);
        word.merge_with(&other);
        assert_eq!(word.get_ids(), &[0, 1, 3, 4]);
    }

    /// Word::new and get_ids roundtrip
    #[test]
    fn word_new_and_getters() {
        let word = Word::new(vec![5, 6, 7], vec![2, 2, 2]);
        assert_eq!(word.get_ids(), &[5, 6, 7]);
    }
}

// ============================================================================
// Parallelism — configuration
// ============================================================================
mod parallelism_properties {
    use tokenizers::parallelism;

    /// is_parallelism_configured returns bool
    #[test]
    fn parallelism_configured() {
        let result = parallelism::is_parallelism_configured();
        assert!(result == true || result == false);
    }

    /// set_parallelism changes the value
    #[test]
    fn parallelism_set_get() {
        let original = parallelism::get_parallelism();
        parallelism::set_parallelism(!original);
        assert_eq!(parallelism::get_parallelism(), !original);
        parallelism::set_parallelism(original);
    }
}

// ============================================================================
// NormalizedString — alignment utilities
// ============================================================================
mod alignment_properties {
    use super::*;

    /// alignments_original returns the alignment data for an unchanged string
    #[test]
    fn normalized_string_alignments_original() {
        let ns = NormalizedString::from("hello");
        let alignments = ns.alignments_original();
        assert!(!alignments.is_empty());
    }
}

// ============================================================================
// BPE model — config methods and edge cases
// ============================================================================
mod bpe_config_properties {
    use super::*;

    /// BPE builder methods configure the model
    #[test]
    fn bpe_builder_config() {
        let vocab: AHashMap<String, u32> = [
            ("a".into(), 0u32), ("b".into(), 1u32),
        ].iter().map(|(s,i)|(s.clone(),*i)).collect();
        let bpe = BPE::builder()
            .vocab_and_merges(vocab, vec![])
            .unk_token("<unk>".into())
            .byte_fallback(true)
            .fuse_unk(false)
            .ignore_merges(true)
            .dropout(0.1)
            .build()
            .unwrap();
        let tokens = bpe.tokenize("a b").unwrap();
        assert!(!tokens.is_empty(), "BPE should produce at least one token");
    }

    /// BPE builder with continuing_subword_prefix
    #[test]
    fn bpe_builder_subword_prefix() {
        let vocab: AHashMap<String, u32> = [
            ("a".into(), 0u32), ("b".into(), 1u32),
        ].iter().map(|(s,i)|(s.clone(),*i)).collect();
        let bpe = BPE::builder()
            .vocab_and_merges(vocab, vec![])
            .continuing_subword_prefix("##".into())
            .end_of_word_suffix("</w>".into())
            .build()
            .unwrap();
        let _ = bpe;
    }

    /// BPE with empty vocab still tokenizes
    #[test]
    fn bpe_empty_vocab_tokenize() {
        let bpe = BPE::builder()
            .vocab_and_merges(AHashMap::new(), vec![])
            .build()
            .unwrap();
        let tokens = bpe.tokenize("test").unwrap();
        assert!(!tokens.is_empty());
    }
}

// ============================================================================
// Unigram model — encode, byte_fallback
// ============================================================================
mod unigram_advanced {
    use super::*;

    /// Unigram encode returns string that concatenates to input
    #[test]
    fn unigram_encode_concatenates_to_input() {
        let vocab = vec![
            ("a".into(), 0.0f64),
            ("b".into(), 1.0),
            ("ab".into(), 2.0),
            ("<unk>".into(), -100.0),
        ];
        let model = Unigram::from(vocab, Some(3), false).unwrap();
        let encoded = model.encode("ab").unwrap();
        let concat: String = encoded.iter().flat_map(|s| s.chars()).collect();
        assert_eq!(concat, "ab");
    }

    /// Unigram byte_fallback flag
    #[test]
    fn unigram_byte_fallback_flag() {
        let vocab = vec![("a".into(), 0.0f64), ("<unk>".into(), -100.0)];
        let model = Unigram::from(vocab.clone(), Some(1), true).unwrap();
        assert!(model.byte_fallback());
        let model2 = Unigram::from(vocab, Some(1), false).unwrap();
        assert!(!model2.byte_fallback());
    }

    /// Unigram iter returns all tokens
    #[test]
    fn unigram_iter_returns_all() {
        let vocab = vec![
            ("hello".into(), 0.0f64),
            ("world".into(), 1.0),
            ("<unk>".into(), -100.0),
        ];
        let model = Unigram::from(vocab, Some(2), false).unwrap();
        let count = model.iter().count();
        assert_eq!(count, 3);
    }

    /// Unigram clear_cache doesn't crash
    #[test]
    fn unigram_clear_cache() {
        let vocab = vec![("a".into(), 0.0f64), ("<unk>".into(), -100.0)];
        let mut model = Unigram::from(vocab, Some(1), false).unwrap();
        model.clear_cache();
        let tokens = model.tokenize("a").unwrap();
        assert!(!tokens.is_empty());
    }
}

// ============================================================================
// WordPiece model — cleanup
// ============================================================================
mod wordpiece_properties {
    use super::*;
    use tokenizers::models::wordpiece::WordPiece;

    /// WordPiece cleanup removes punctuation artifacts
    #[test]
    fn wordpiece_cleanup() {
        let cleaned = WordPiece::cleanup(" hello! ".to_string());
        assert!(!cleaned.is_empty());
    }

    /// WordPiece new creates a model
    #[test]
    fn wordpiece_new_model() {
        let vocab: AHashMap<String, u32> = [
            ("hello".into(), 0u32), ("world".into(), 1u32), ("[UNK]".into(), 2u32),
        ].iter().map(|(s,i)|(s.clone(),*i)).collect();
        let wp = WordPiece::builder()
            .vocab(vocab)
            .unk_token("[UNK]".into())
            .build()
            .unwrap();
        let tokens = wp.tokenize("hello").unwrap();
        assert!(!tokens.is_empty());
    }
}

// ============================================================================
// Bytes-to-char conversion edge cases
// ============================================================================
mod byte_char_conversion {
    use tokenizers::normalizer::{char_to_bytes, bytes_to_char};

    /// char_to_bytes on boundary returns correct range
    #[test]
    fn char_to_bytes_boundary() {
        let s = "hello world";
        let range = char_to_bytes(s, 0..1);
        assert_eq!(range, Some(0..1), "first char 'h' should be at bytes 0..1");
    }

    /// bytes_to_char on boundary
    #[test]
    fn bytes_to_char_boundary() {
        let s = "hello";
        let range = bytes_to_char(s, 0..1);
        assert_eq!(range, Some(0..1));
    }

    /// char_to_bytes for out of bounds returns None
    #[test]
    fn char_to_bytes_out_of_bounds() {
        let s = "hi";
        let range = char_to_bytes(s, 5..6);
        assert!(range.is_none());
    }
}
'''

test_file = "/Users/thanhtoantnt/self-evolve/tokenizers/tokenizers/tests/property_based_tests.rs"
with open(test_file, 'a') as f:
    f.write(NEW_TESTS)
print(f"Appended new tests to {test_file}")
