# Benchmark protocols

## Track A: original independent character-mask development task

This historical development protocol uses 1,686 development records and 46,994 masked positions. The reported values are the original experiment summaries: historical 64/2 at 3k steps 18.13%; 64/2 at 30k 19.95%; 128/4 at 30k 27.26%; weighted 128/4 at 30k 27.04%; bidirectional character 5-gram 28.66%. The n-gram uses train-only counts and was not run on the project test split. This protocol's fixed character-mask positions and its reported accuracy must not be merged with Track B.

## Track B: common Unicode-span development task

This protocol uses the same 1,686 development records and 8,326 shared masked Unicode codepoints. A deterministic mask seed (202) defines paired candidates. Text is NFC-normalized and truncated at a complete grapheme boundary that fits in the 64-codepoint view. For tokenizer models, candidate spans are expanded to the union of all overlapping tokenizer boundaries until stable. This ensures common hidden Unicode spans and visible context, but may enlarge spans beyond the original candidate.

Four pretrained tokenizer-based MLMs receive native masked token IDs and predict all masked native-token positions in one forward pass. BharatDLM uses its iterative character sampler. The character 5-gram predicts masked codepoints using its train-only context counts. These are distinct decoding procedures; the benchmark reports them transparently, but it is not a perfectly identical-tokenization/decoder comparison. Tokenizer boundary expansion also changes the effective span size for the pretrained models.

## Metrics and uncertainty

Track B primary character accuracy is edit-aligned over decoded spans; direct same-position accuracy is separately stored because insertions/deletions make the two differ. CER is Levenshtein distance divided by gold span length. Exact-span accuracy requires the reconstructed hidden span to match exactly. Space metrics use a deterministic edit alignment. Resource timing is a single-machine CPU diagnostic.

Source-group bootstrap samples composite `(source_corpus, source_group_id)` clusters with replacement within corpus while retaining method pairing. For entropy decoder results it uses 10,000 replicates, seed 20261231, 1,041 development clusters (355 IndicCorpV2, 686 PHINC), and the same draws across three finite checkpoint seeds. It is conditional on these seeds and one mask seed and does not quantify mask-seed variability. The fixed development set has repeatedly informed prior work; intervals do not restore confirmatory status.

## Test split

The project test split was inspected post hoc in earlier experiments. It is not a fresh untouched test set. Do not call any result in this handoff a confirmatory held-out test result. A new source-disjoint corpus or newly collected data is needed for confirmatory evaluation.
