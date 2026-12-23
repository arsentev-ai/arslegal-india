"""Quick start: rank Supreme Court of India decisions for an Indian court judgment or a legal question.

    pip install -r requirements.txt
    python examples/quickstart.py                                  # built-in example
    python examples/quickstart.py --query "your text or question"
    python examples/quickstart.py --query-file judgment.txt --docs-dir decisions/   # one .txt per decision
    MODEL=./local-copy python examples/quickstart.py               # weights from a local folder

The query and the candidate texts below are invented for this demo. They are not real cases.
"""
import argparse
import os
from pathlib import Path

from sentence_transformers import SentenceTransformer

MODEL = os.environ.get("MODEL", "arsentev-ai/arslegal-india")
QUERY_TOKENS, DOC_TOKENS = 2048, 1024      # lengths used in training and in all reported results

QUERY = (
    "The petitioner challenges his conviction under Section 138 of the Negotiable Instruments Act. "
    "He admits his signature on the cheque but says it was handed over blank, as security for a loan that he "
    "had already repaid. The trial court applied the presumption under Section 139 and held that he had led no "
    "evidence to rebut it. The question before this Court is whether the accused can rebut the presumption on a "
    "preponderance of probabilities, relying on the documents of the complainant."
)

DOCS = {
    "A. Dishonoured cheque": (
        "Appeal by the complainant in a cheque dishonour case. The Court considers the statutory presumption that "
        "a cheque was issued in discharge of a legally enforceable debt, the burden on the accused, and the "
        "standard of proof needed to rebut it."
    ),
    "B. Circumstantial evidence": (
        "Criminal appeal against conviction for murder under Section 302 of the Indian Penal Code. There was no "
        "eyewitness. The Court examines whether the chain of circumstances is complete and excludes every "
        "hypothesis except the guilt of the accused."
    ),
    "C. Land acquisition": (
        "Appeals by landowners seeking higher compensation for agricultural land acquired for a public purpose. "
        "The Court discusses market value, comparable sale instances and deductions for development."
    ),
    "D. Service law": (
        "A government employee was removed from service after a departmental inquiry. The Court considers "
        "whether the punishment was disproportionate and the limits of judicial review in disciplinary matters."
    ),
}


def encode(model: SentenceTransformer, texts, max_tokens: int):
    """Mean pooling and L2 normalisation are part of the model; no prefixes are needed."""
    model.max_seq_length = max_tokens
    return model.encode(texts, convert_to_tensor=True)


def rank(model: SentenceTransformer, query: str, docs: dict):
    q = encode(model, [query], QUERY_TOKENS)
    d = encode(model, list(docs.values()), DOC_TOKENS)
    scores = (q @ d.T)[0].tolist()          # vectors are normalised, so this is cosine similarity
    return sorted(zip(docs, scores), key=lambda x: -x[1])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--query", help="judgment text or question")
    ap.add_argument("--query-file", help="text file with the judgment")
    ap.add_argument("--docs-dir", help="folder with .txt files, one decision per file")
    ap.add_argument("--top", type=int, default=10)
    a = ap.parse_args()
    query = Path(a.query_file).read_text(encoding="utf-8") if a.query_file else (a.query or QUERY)
    docs = ({p.name: p.read_text(encoding="utf-8") for p in sorted(Path(a.docs_dir).glob("*.txt"))}
            if a.docs_dir else DOCS)
    model = SentenceTransformer(MODEL)
    ranked = rank(model, query, docs)
    print(f"{len(docs)} candidate decisions, best match first (cosine similarity)\n")
    for name, score in ranked[: a.top]:
        print(f"{score:.3f}  {name}")
