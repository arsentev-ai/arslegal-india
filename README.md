<p align="center">
  <img alt="ArsLegal India" src="assets/logo.png" width="480">
</p>

<h3 align="center">The Indian legal embedding model that finds the Supreme Court judgments a case should cite</h3>

<p align="center">
  Trained from scratch on an archive of 19.5M Indian court judgments by <a href="https://arsentev.ai">Evgenii Arsentev</a>
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> •
  <a href="#results">Results</a> •
  <a href="#why-i-built-it">Why I built it</a> •
  <a href="https://huggingface.co/arsentev-ai/arslegal-india">Hugging Face</a> •
  <a href="https://doi.org/10.5281/zenodo.25567509">DOI</a>
</p>

<p align="center"><img alt="License: ArsLegal India Community" src="https://img.shields.io/badge/license-ArsLegal_Community-blue"> <img alt="Free under 1M USD revenue" src="https://img.shields.io/badge/free-under_%241M_revenue-brightgreen"> <img alt="150M parameters" src="https://img.shields.io/badge/params-150M-orange"> <img alt="sentence-transformers" src="https://img.shields.io/badge/sentence--transformers-ready-blueviolet"></p>

## Highlights

- **3.6× better than keyword search** at finding the precedents a judgment cites: R@10 0.647 against 0.178 for BM25 and 0.162 for Qwen3-Embedding-0.6B, on the task it was built for.
- **Best of the Indian legal models.** Ahead of InLegalBERT and nyaya-embed-v1 on all three published benchmarks (IL-PCR, IL-PCSR precedents and statutes).
- **Small.** 150M parameters, four times smaller than Qwen3-Embedding-0.6B. It runs on a laptop CPU.
- **Built for Indian law from the ground up.** Trained from scratch with its own legal vocabulary, so "appellant", "IPC" and "SCC" are words to it, not fragments.
- **Drop-in.** Works with sentence-transformers, 768-d vectors, no prefixes, up to 8,192 tokens.
- **Free** for researchers, lawyers, students and companies under USD 1M revenue.

## Why I built it

I'm Evgenii Arsentev, co-founder of [Ask-Ayurveda](https://ask-ayurveda.com) and [AskDocDoc](https://askdocdoc.com). I do business in India, and to do it right I need to know Indian law well and follow it: what the statute says, and how the Supreme Court applies it. The open models I tried couldn't find the right judgments, so I built my own. ArsLegal India finds the Supreme Court decisions that bear on a question, so the research is in hand before a decision is made. The final call stays with a lawyer.

## Results

<p align="center"><img alt="R@10 on citation search: this model 0.647, BM25 0.178, Qwen3-Embedding-0.6B 0.162, bge-m3 0.124, multilingual-e5-large 0.074, nyaya-embed-v1 0.054, InLegalBERT 0.013" src="assets/chart-results.png" width="820"></p>

On its own job, finding the Supreme Court decisions a judgment cites, it puts **64.7%** of them in the top 10. That's 3.6× more than BM25 and 4× more than Qwen3-Embedding-0.6B. This is the task it was trained for, and the other models were used as published, so read the gap as what task-specific training buys.

<details>
<summary><b>Full table</b> · R@10, R@100, MRR@10</summary>

| Model | R@10 | R@100 | MRR@10 |
|---|---|---|---|
| **This model** | **0.647** | **0.788** | **0.638** |
| BM25 | 0.178 | 0.386 | 0.117 |
| [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) | 0.162 | 0.414 | 0.125 |
| [bge-m3](https://huggingface.co/BAAI/bge-m3) | 0.124 | 0.293 | 0.094 |
| [multilingual-e5-large](https://huggingface.co/intfloat/multilingual-e5-large) | 0.074 | 0.193 | 0.064 |
| [nyaya-embed-v1](https://huggingface.co/NyayaLabs98/nyaya-embed-v1) (Indian law) | 0.054 | 0.176 | 0.049 |
| [InLegalBERT](https://huggingface.co/law-ai/InLegalBERT) (Indian law) | 0.013 | 0.043 | 0.011 |

2,000 held-out decisions with their citations cut out of the text, 38,383 Supreme Court of India decisions as candidates. The same 2,000 queries were used to pick the released checkpoint.

</details>

## Quick start

```bash
pip install -U sentence-transformers
```

```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("arsentev-ai/arslegal-india")

judgment = (
    "The petitioner challenges his conviction under Section 138 "
    "of the Negotiable Instruments Act. He admits signing the cheque "
    "but says it was handed over blank, as security for a loan."
)
decisions = [
    "Cheque dishonour: the presumption of a legally enforceable debt and its rebuttal.",
    "Murder conviction without an eyewitness: is the chain of circumstances complete?",
    "Compensation for acquired agricultural land: market value and comparable sales.",
]

print(model.encode([judgment]) @ model.encode(decisions).T)
# [[0.604 0.211 0.102]]  the cheque case comes first
```

Demo texts are invented. [`examples/quickstart.py`](examples/quickstart.py) runs the same search on your own files. Vectors are 768-d and L2-normalised, so the dot product is the cosine. No prefixes.

<details>
<summary><b>Plain transformers</b> and the exact lengths used in the evaluation</summary>

```python
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

name = "arsentev-ai/arslegal-india"
tok = AutoTokenizer.from_pretrained(name)
model = AutoModel.from_pretrained(name).eval()

@torch.inference_mode()
def encode(texts, max_length):
    b = tok(texts, max_length=max_length, truncation=True, padding=True, return_tensors="pt")
    h = model(**b).last_hidden_state
    m = b["attention_mask"].unsqueeze(-1).to(h.dtype)
    return F.normalize((h * m).sum(1) / m.sum(1), dim=-1)      # mean pooling, then L2 norm

scores = encode([judgment], 2048) @ encode(decisions, 1024).T   # query 2,048 tokens, decisions 1,024
```

With sentence-transformers, set `model.max_seq_length = 2048` before encoding a long judgment; 1,024 (the default) is what decisions used in training.

</details>

## Published benchmarks

<p align="center"><img alt="R@10 on IL-PCR, IL-PCSR precedents and IL-PCSR statutes for seven systems; the numbers are in the table below" src="assets/chart-external.png" width="820"></p>

On [IL-PCR](https://aclanthology.org/2023.acl-long.777/) (ACL 2023) and [IL-PCSR](https://aclanthology.org/2025.emnlp-main.738/) (EMNLP 2025) it is the best of the Indian legal models on all three tasks, and ahead of bge-m3 and e5 on IL-PCSR. Qwen3-Embedding-0.6B is stronger on IL-PCR and on statutes, so if your task looks like those, test it too. Each benchmark was run once, after the model was chosen; no model was tuned on them.

<details>
<summary><b>Full table</b> · R@10 and MAP, clean subset</summary>

| Model | IL-PCR R@10 | IL-PCR MAP | IL-PCSR prec. R@10 | IL-PCSR prec. MAP | IL-PCSR stat. R@10 | IL-PCSR stat. MAP |
|---|---|---|---|---|---|---|
| [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) | **0.423** | **0.344** | 0.291 | **0.170** | **0.305** | **0.207** |
| **This model** | 0.350 | 0.287 | 0.295 | 0.152 | 0.235 | 0.159 |
| BM25 | 0.375 | 0.290 | **0.307** | **0.170** | 0.184 | 0.121 |
| [bge-m3](https://huggingface.co/BAAI/bge-m3) | 0.371 | 0.301 | 0.217 | 0.137 | 0.178 | 0.107 |
| [nyaya-embed-v1](https://huggingface.co/NyayaLabs98/nyaya-embed-v1) | 0.325 | 0.246 | 0.160 | 0.093 | 0.186 | 0.120 |
| [multilingual-e5-large](https://huggingface.co/intfloat/multilingual-e5-large) | 0.291 | 0.210 | 0.131 | 0.083 | 0.138 | 0.078 |
| [InLegalBERT](https://huggingface.co/law-ai/InLegalBERT) | 0.209 | 0.144 | 0.088 | 0.043 | 0.051 | 0.025 |
| This model, clean subset \* | 0.357 | 0.270 | 0.269 | 0.142 | 0.213 | 0.131 |

\* About half of the IL-PCR and IL-PCSR test decisions are in my training archive. The clean subset keeps only test decisions it never saw (116, 293 and 294 queries); it is a different set of queries, so compare it with the rows above only roughly. Candidate pools were not checked.

</details>

## Model details

| | |
|---|---|
| Architecture | ModernBERT-base, trained from random weights with its own legal vocabulary |
| Parameters | 150M (bge-m3 has 568M, Qwen3-Embedding-0.6B has 600M) |
| Output | 768-d, mean pooling, L2-normalised, cosine similarity |
| Context | up to 8,192 positions; evaluated with 2,048-token queries and 1,024-token decisions |
| Language | English (Indian court decisions) |
| Training data | archive of 19.5M Indian High Court and Supreme Court decisions ([AWS Open Data](https://registry.opendata.aws/indian-supreme-court-judgments/), Dattam Labs, CC BY 4.0) |
| Hardware | one 24 GB GPU, about 4 days |
| License | ArsLegal India Community License: free, including commercial use, under USD 1M revenue and funding; larger companies need a commercial license |

## Limitations

- **Search, not legal advice.** A high score means two texts are close; it doesn't say whether a decision is still good law. Read it before you rely on it.
- **Reads the beginning.** 2,048 tokens of the query and 1,024 of a decision; split long judgments into parts.
- **Built for judgments as queries.** Short questions work in the demo but weren't measured; statutes are a side skill.
- **English only.** Not trained or tested on Hindi or other Indian languages.

## License and citation

**Free for researchers, lawyers, students and companies with under USD 1M in yearly revenue and under USD 1M in outside funding**, including commercial use, under the [ArsLegal India Community License](LICENSE). Larger companies, or anyone building a funded product on it, need a commercial license: open an issue titled "Commercial license" on [GitHub](https://github.com/arsentev-ai/arslegal-india) or reach me through [arsentev.ai](https://arsentev.ai). Any product built on the model must show "Built with ArsLegal India by Evgenii Arsentev".

Independent work, not affiliated with the authors of InLegalBERT, IL-PCR or IL-PCSR. Training data: Indian High Court and Supreme Court judgments on AWS Open Data (Dattam Labs, CC BY 4.0); attribution in [NOTICE](NOTICE). IL-PCR and IL-PCSR were used for evaluation only and are not redistributed.

```bibtex
@software{arsentev_2026_arslegal_india,
  author    = {Arsentev, Evgenii},
  title     = {ArsLegal India: an Indian legal embedding model trained from scratch},
  year      = {2026},
  version   = {1.1.0},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25567509},
  url       = {https://huggingface.co/arsentev-ai/arslegal-india}
}
```

## About the author

**Evgenii Arsentev** is a co-founder of [Ask-Ayurveda](https://ask-ayurveda.com) and [AskDocDoc](https://askdocdoc.com). He trains open models for real problems in his own business and publishes them with honest measurements, including the tests where another model wins.

[arsentev.ai](https://arsentev.ai) · [all open models](https://arsentev.ai/models) · [ORCID 0000-0002-9120-7298](https://orcid.org/0000-0002-9120-7298) · [Wikidata](https://www.wikidata.org/wiki/Q141398931) · [GitHub](https://github.com/arsentev-ai) · [Hugging Face](https://huggingface.co/arsentev-ai)
