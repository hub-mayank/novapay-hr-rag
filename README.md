# Corporate HR, Compensation & Benefits Policy Assistant

Mayank Rajput · Hitech GenAI Bi-Weekly Part 2 · Project 4

This Python application answers employee questions using only the 50-page NovaPay manual. Each supported answer includes the PDF page that contains it.

## How it works

1. **Ingest.** pypdf extracts each page separately. The script removes repeated banners and administrative notes, then normalizes whitespace.
2. **Chunk.** Windows of up to 850 characters overlap by about 120 characters. Splits favor word boundaries and never cross pages. The assigned PDF produced 97 chunks.
3. **Embed and store.** Sentence Transformers uses `all-MiniLM-L6-v2` to encode each chunk as a normalized 384-dimensional vector. A local ChromaDB PersistentClient stores vectors, text and one-based page numbers in `chroma_db/`.
4. **Retrieve.** The PDF fingerprint identifies the collection. Subsequent runs reuse its document embeddings. Each query is embedded and matched against the three nearest chunks by cosine similarity. Only the strongest match is sent to the model.
5. **Answer.** Llama 3.2 3B Instruct runs locally through llama.cpp. It extracts a supporting paragraph. The program requires an exact match after whitespace normalization and obtains the page from ChromaDB metadata. Similarity below 0.35, missing evidence or unsupported output returns `{"answer": "[not found]", "sources": []}`.

The design favors single-page answers. A check for separately phrased subquestions rejects some partial matches. Questions requiring evidence across pages may return no answer.

## Run locally

Tested on macOS with Python 3.14.6. Install llama.cpp and Ollama with Homebrew. If Ollama is not running, start `ollama serve` in another terminal before pulling the model.

```bash
brew install llama.cpp ollama
ollama pull llama3.2:3b
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
mkdir -p data
```

Place the instructor-provided file at `data/novapay_global_hr_manual_50p.pdf`. Its distribution restriction excludes it from this repository. Run all five questions with:

```bash
python3 main.py
```

The first run needs access to download MiniLM unless already cached. Run again to confirm that ChromaDB reports reloading 97 chunks. To rebuild from scratch, move the local `chroma_db/` directory out of the project and rerun.

No API keys are required. Optional settings go in a local `.env` based on `.env.example`. Set `MODEL_PATH` to use an existing Llama 3.2 3B Instruct GGUF instead of Ollama's model file. With MiniLM cached, set `HF_HUB_OFFLINE=1` for offline operation.

```python
from main import answer
print(answer("What is the paternity leave entitlement?"))
```

## Expected versus actual results

I checked the policy amounts, conditions and page numbers against the PDF. The two missing topics were checked across all 50 pages.

| Question | Expected from the PDF | Actual result | Match |
|---|---|---|---|
| 1 | 12-month cliff, 25% at cliff, 48 months total, 75% over 12 quarters | All terms included, p. 11 | Yes |
| 2 | No Friday menu | `[not found]` | Yes |
| 3 | USD 350 per night excluding local occupancy taxes, prior VP Finance approval above the cap | Cap, exclusion and approval included, p. 27 | Yes |
| 4 | 6 weeks fully paid within 6 months of birth | 30 working days within 26 weeks, p. 39 | Yes |
| 5 | No consumer gold card APR | `[not found]` | Yes |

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

## Course reference

The [faculty ingestion and retrieval examples](https://github.com/provks/GenAI/tree/main/rag) informed the workflow. The local models keep the manual on the computer during inference.
