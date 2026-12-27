# BioBERT + BiGRU for Biomedical Named Entity Recognition

Biomedical NLP project by Burma Surya Kaushik (Spring 2026, University of Nebraska at Omaha). The pipeline identifies Gene Ontology (GO) entity spans in biomedical articles using the CRAFT corpus.

## Architecture

IOB-labeled text → BioBERT subword tokenization → frozen BioBERT encoder → bidirectional GRU (128 units per direction) → dropout (0.3) → token classifier (B-GO, I-GO, O).

The model ignores special, padded and subsequent subword positions using a masked sparse categorical cross-entropy loss. It uses Adam (learning rate 0.0002); the recorded experiment trained for one epoch with maximum sequence length 128 and batch size 16.

## Recorded original experiment

| Metric | Value |
|---|---:|
| Entity precision | 94.47% |
| Entity recall | 97.03% |
| Entity F1 | 95.74% |

These metrics come from the saved output of the original notebook and agree with the final course report and presentation. They have **not** been independently reproduced for this repository.

The original notebook reports 125,846 sentence-like sequences: 100,677 training, 12,584 validation and 12,585 test. The split was random at the sentence-sequence level, not grouped by article. Sentences from the same article or repeated text across GO modules may therefore appear in multiple splits. An article-grouped evaluation is a recommended next step; the reported metric is not evidence of article-level generalization.

## Reproduce

1. Open `biobert_bigru_ner.ipynb` in Google Colab, preferably with a GPU runtime.
2. Place the preprocessed CRAFT TSV next to the notebook with the filename `CRAFT_GO_ALL_by_module.iob (1).tsv`, or adjust `DATA_FILE`.
3. Run the cells sequentially. The first cell installs the recorded dependencies; network access is required to access the pretrained BioBERT checkpoint.
4. Results, label mapping, test predictions and trained weights are generated in `week2_submission_outputs/`.

The required input TSV header is:
```text
module    token    iob_tag    go_id    go_term    article_id    start    end
```
with tab separators and optional blank-line sequence delimiters. The dataset was previously prepared by converting CRAFT Knowtator XML annotation spans to IOB labels across the GO_BP, GO_CC and GO_MF modules. The Week 1 preprocessing code, exact combined TSV, and trained weights have not been recovered for this repository. Obtain the authorized dataset and respect its distribution terms; do not commit raw corpus data or weights without permission.

## Verification and limitations

The published notebook preserves the original source and recorded model training/evaluation outputs. Two raw-input preview outputs and notebook-service metadata were removed for portfolio presentation. All ordinary Python cells passed syntax checks, and the original TSV parser and sentence grouping function passed a synthetic smoke test. Full model training has not been rerun because the exact TSV is missing. Environment compatibility can vary; the original recorded run used TensorFlow 2.19.0 and Transformers 4.41.2.

## Future work

- Split by article and remove duplicate or overlapping sequences to reduce leakage risk.
- Compare GO modules separately; evaluate multiple training epochs.
- Examine truncation and span errors; compare a CRF decoding layer.

## References

- Devlin et al. (2019), BERT.
- Lee et al. (2020), BioBERT.
- Bada et al. (2012), Concept annotation in the CRAFT corpus.
- Cho et al. (2014), RNN encoder-decoder and GRU.
