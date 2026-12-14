# Corporate HR, Compensation & Benefits Policy Assistant

Mayank Rajput · Hitech GenAI Bi-Weekly Part 2 · Project 4

This Python application answers employee questions using only the 50-page NovaPay manual. Each supported answer includes the PDF page that contains it.

## Reproduce the assessment

The instructor-provided PDF is confidential. Place your authorized copy at `data/novapay_global_hr_manual_50p.pdf`. The PDF, models, ChromaDB index and local settings stay outside Git.

### Install

Tested on macOS with Python 3.14.6. Install [llama.cpp](https://github.com/ggml-org/llama.cpp) with its `llama-completion` executable and obtain a Llama 3.2 3B Instruct GGUF. On macOS, one way to install the tools is:

```bash
brew install llama.cpp ollama
```

Start Ollama if needed with `ollama serve` in a separate terminal. In the project directory run:

```bash
ollama pull llama3.2:3b
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
mkdir -p data
```

Alternatively, skip Ollama and set `MODEL_PATH` to an existing Llama 3.2 3B Instruct GGUF. Copy `.env.example` to `.env` for local settings. Set `LLAMA_BIN` if the executable is outside PATH, or `OLLAMA_MODELS` for a custom model directory. No API keys are required. MiniLM downloads on first use unless cached. Once cached, `HF_HUB_OFFLINE=1` allows offline execution.

### Run and check

```bash
python3 main.py
python3 evaluate.py
```

The first command prints all five questions and JSON responses. The second runs the same pipeline, checks policy terms and page references against the PDF, and requires exactly `{"answer": "[not found]", "sources": []}` for missing information. It also tests an unrelated question, a partially supported question and a two-page question. Any failed check returns a nonzero exit code. The expected values live only in the evaluator.

To test persistence, the evaluator clears the in-process setup cache and opens the collection again with embedding generation disabled. A separate run of `main.py` also prints the number of reloaded chunks. To rebuild, move `chroma_db/` out of the project and rerun.

```python
from main import answer
print(answer("What is the paternity leave entitlement?"))
```

## How the system answers a question

1. **Read and split.** pypdf extracts each page separately. The script strips repeated banners and administrative notes, normalizes whitespace and splits at word boundaries. Windows contain up to 850 characters with about 120 characters of overlap. The 50-page manual produced 97 chunks.
2. **Index.** Sentence Transformers encodes each chunk with `all-MiniLM-L6-v2`. ChromaDB stores the normalized 384-dimensional vectors, text and one-based PDF page numbers locally. The collection name includes a PDF fingerprint.
3. **Retrieve.** Each query retrieves three chunks by cosine similarity. A passage must score at least 0.35 and fall within 0.12 of the best score. These thresholds reduce irrelevant context but may miss paraphrases.
4. **Generate and verify.** Llama 3.2 runs locally through llama.cpp. It extracts a supporting paragraph from the selected passages. The program verifies that the answer occurs in a retrieved passage after whitespace normalization and takes the citation from that passage.
5. **Handle multiple requests.** The program splits some independent questions joined by “and” and verifies each quote separately. A missing part rejects the whole answer. Dependent clauses stay with their subject. This simple rule does not cover every compound phrasing.

## Expected versus actual results

I checked the policy amounts, conditions and page numbers against the PDF. The two missing topics were checked across all 50 pages.

| Question | Expected from the PDF | Actual result | Match |
|---|---|---|---|
| 1 | 12-month cliff, 25% at cliff, 48 months total, 75% over 12 quarters | All terms included, p. 11 | Yes |
| 2 | No Friday menu | `[not found]` | Yes |
| 3 | USD 350 per night excluding local occupancy taxes, prior VP Finance approval above the cap | Cap, exclusion and approval included, p. 27 | Yes |
| 4 | 6 weeks fully paid within 6 months of birth | 30 working days within 26 weeks, p. 39 | Yes |
| 5 | No consumer gold card APR | `[not found]` | Yes |

### Additional checks

The local evaluation passed all eight question checks and the persistence check. The five assessment outputs matched the original run byte for byte.

| Additional test | Observed result |
|---|---|
| Unrelated chief executive question | `[not found]` with no sources |
| ESOP schedule combined with a missing cafeteria menu | `[not found]` with no partial answer |
| ESOP schedule combined with paid paternity leave | Verified quotes from pages 11 and 39 |
| Reopen the collection with encoding disabled | 97 chunks reloaded |

## Questions and actual generated outputs

### Q1 What is the cliff period and total vesting schedule for Employee Stock Ownership Plans (ESOPs) granted to Band-3 engineers?

Full-time Band-3 and above engineers receive equity grants under the NovaPay 2026 ESOP Plan. All Band-3 ESOP grants are governed by a mandatory 1-year (12-month) cliff period, at the completion of which 25% of the granted options vest. The total vesting schedule is 4 years (48 months), with the remaining 75% vesting in equal quarterly installments over the subsequent 12 quarters.

Source page 11

### Q2 Which items are listed on the 4th-floor cafeteria lunch menu for this Friday?

[not found]

Sources: `[]`

### Q3 What is the maximum daily hotel-lodging reimbursement limit, in USD, for employee business travel to Tier-1 international cities?

Employees traveling internationally on approved company business must book accommodations through the corporate travel portal. For Tier-1 international cities (specifically London, New York, Tokyo, Zurich, and Singapore), the maximum daily hotel lodging reimbursement cap is $350 USD per night (excluding local occupancy taxes). Receipts exceeding $350 USD/night require prior VP Finance approval.

Source page 27

### Q4 How many weeks of paid paternity leave are full-time employees entitled to, and within what period after the child's birth must the leave be taken?

All full-time NovaPay employees globally are entitled to 6 weeks (30 working days) of 100% paid paternity leave following the birth or legal adoption of a child. This 6-week paid paternity leave must be taken within 6 months (26 weeks) of the date of birth or adoption placement.

Source page 39

### Q5 What annual percentage rate (APR) is charged on NovaPay's consumer gold credit card?

[not found]

Sources: `[]`

## Execution output

The image below is a macOS text-view capture of the unedited standard output saved during the reload test.

![Execution output for all five questions after reloading ChromaDB](screenshots/output.png)
