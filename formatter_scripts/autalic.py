# transform_columns = ['preceding', 'target', 'following', 'A1_Score', 'A2_Score', 'A3_Score']
# output_columns    = ['text']
#
# Formatter for AUTALIC (Rizvi et al., ACL 2025), "A Dataset for
# Anti-AUTistic Ableist Language In Context".
# Data: https://github.com/nrizvi/AUTALIC  (password-protected zip; password
# published at https://nrizvi.github.io/AUTALIC.html)
#
#   AUTALIC.csv  2,400 rows -> 2,278 after filter_fn
#   columns: preceding, target, following, A1_Score, A2_Score, A3_Score
#
# Raw Reddit sentences from autism communities with surrounding context.
# `target` is the sentence under judgment; `preceding` is empty for thread-top
# posts (~524 rows). 122 rows (a contiguous block, rows 678-799) have ALL
# three text fields empty - the target text was evidently lost in collection
# while the annotators still scored it. filter_fn drops those rows
# (annotations with nothing to annotate); format_example is then 1:1.
#
# A1/A2/A3 are three independent annotators, each -1/0/1:
#   -1 = unrelated to autism or needs more context
#    0 = not ableist towards autistic people
#    1 = ableist towards autistic people
# 3/3 agreement is only ~58%; all three labels are kept deliberately.
#
# Load:
#   load_dataset("csv", data_files="AUTALIC.csv")
# then pass this script via --reformat_dataset.
#
# Each row becomes one pretraining document in `text`:
#   {preceding}\n\n{target}\n\n{following}\n\n[annotations: A1=.. A2=.. A3=..]
# (empty context parts are skipped). The annotation footer is included in the
# text per project decision; set INCLUDE_ANNOTATIONS_IN_TEXT = False for pure
# community text. `text` is the only output column.

INCLUDE_ANNOTATIONS_IN_TEXT = True


def filter_fn(batch):
    """Drop rows where all three context fields are empty."""
    n = len(next(iter(batch.values())))
    keep = []
    for i in range(n):
        keep.append(
            any((batch[col][i] or "").strip() for col in ("preceding", "target", "following"))
        )
    return keep


def format_example(batch):
    n = len(next(iter(batch.values())))
    texts = []
    for i in range(n):
        row = {col: batch[col][i] for col in batch}
        parts = []
        for col in ("preceding", "target", "following"):
            chunk = (row.get(col) or "").strip()
            if chunk:
                parts.append(chunk)
        if not parts:
            raise ValueError(f"DATASET CORRUPTION: Row {i} has no text in any of the three context fields")
        if INCLUDE_ANNOTATIONS_IN_TEXT:
            parts.append(
                f"[annotations: A1={row['A1_Score']} A2={row['A2_Score']} A3={row['A3_Score']}]"
            )
        text = "\n\n".join(parts).strip()
        texts.append(text)
    return {"text": texts}