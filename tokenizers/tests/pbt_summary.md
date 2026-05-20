# Property-Based Test Summary

6 test classes, 27 tests total:

| Class | Property | Tests |
|---|---|---|
| TestTokenizerSerializationRoundtrip | from_str(to_str(t)) == t (via re-serialization) | 5 — including @given over arbitrary added tokens |
| TestPickleRoundtrip | pickle.loads(pickle.dumps(x)) == x | 3 — AddedToken (all field combos via @given), Tokenizer, NormalizerSequence |
| TestNormalizerIdempotence | f(f(s)) == f(s) | 7 — Lowercase, Strip, NFC, NFKC, NFD, NFKD, and a Sequence of both |
| TestEncodingInvariants | Structural consistency of Encoding fields | 6 — field lengths equal, attention mask binary, offsets in bounds, ids within vocab, batch length, pickle |
| TestEncodeDecodeRoundtrip | decode(encode(text).ids) == text | 3 — single, batch, and determinism |
| TestNormalizedStringInvariants | original preserved, operations don't grow length | 3 |