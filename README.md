# 🚛 Freight Ops Copilot: an AI logistics operations platform for a Port Klang 3PL

[![Live demo](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://supply-chain-ai-copilot-rul.streamlit.app/)
[![CI](https://github.com/kl2412018279-ux/supply-chain-ai-copilot/actions/workflows/ci.yml/badge.svg)](https://github.com/kl2412018279-ux/supply-chain-ai-copilot/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![Cost](https://img.shields.io/badge/running%20cost-%240-brightgreen)

**🚀 [Live demo](https://supply-chain-ai-copilot-rul.streamlit.app/)**: try the platform in your browser. The free host sleeps when idle, so the first load can take about 30 seconds.

An **AI-powered logistics operations platform** for a **Malaysian third-party logistics (3PL) provider at Port Klang**: the kind of company that handles customs clearance, container haulage, warehousing and final delivery of **chemicals, palm oil and plastics** for international freight forwarders.

It is a web application that brings the ops team's daily tools into one place: a **control tower** for demurrage and margin, **RM quoting**, a **route & carrier planner**, **delay-risk prediction**, **volume forecasting**, **document intake**, a **haulier scorecard** and an **AI copilot** (chat assistant) that answers questions by calling the same tools. Everything shares one database, one REST API and one agent layer.

> **Case study, not a real company.** The platform is built for *Muara Logistics Sdn Bhd*, a **fictional** company modelled on typical Port Klang ground-handling 3PLs. All volumes are synthetic, and all rates are clearly labelled examples, see [Rate card](#rate-card-rm). This is an independent portfolio project, not affiliated with any company.

![Control tower: free-time clock, margin leakage and arrivals at risk](docs/images/control-tower.png)

| Quote builder | Volume forecast |
|---|---|
| ![Quote page: itemised RM cost breakdown](docs/images/quote.png) | ![Forecast page: weekly TEU actual vs forecast](docs/images/forecast.png) |
| **Route & carrier planner** | **Delay-risk prediction** |
| ![Route planner: options ranked by price, transit time, reliability and cargo safety](docs/images/planner.png) | ![Delay risk: probabilities and risk drivers](docs/images/delay-risk.png) |
| **Document intake (B/L extraction)** | **Haulier scorecard (dark mode)** |
| ![Document intake: extracted fields and validation](docs/images/intake.png) | ![Haulier scorecard with compliance evidence](docs/images/hauliers-dark.png) |

## What it does

| Question an ops team asks | What the platform does |
|---|---|
| *"Which containers are about to incur demurrage?"* | **Control tower / free-time clock**: every live import box with its last free day, **demurrage + port storage** until gate-out and **detention** until the empty is returned, RM already accrued and RM at the planned move, and the next action (book a haulier, chase the K1 release, return the empty). |
| *"Where are we losing margin?"* | **Margin leakage** over the job log: quoted vs actual gross margin and the RM lost to each leak (unbilled waiting time, demurrage/detention absorbed, late-delivery penalties, damage claims, diesel above quote), by customer and by lane, with the loss-making jobs listed. |
| *"Quote 2 × 40ft palm oil from Westport to Pasir Gudang"* | Builds an **itemised quote in RM** on the **real truck road distance** (OpenRouteService, with the road drawn on the map and turn-by-turn directions): diesel, truck maintenance, driver, tolls, Westports handling, customs (K1/K2), cargo surcharges, warehousing and **margin in RM**, plus the diesel litres the job burns. |
| *"Compare truck vs rail for chemicals to Penang"* | Prices every transport mode side by side with its **door-to-door transit days** and reports the **extra RM paid per transit day saved**. |
| *"How many palm oil containers next month?"* | **LightGBM TEU forecast** per commodity, with Chinese New Year and Hari Raya dips and the Sep–Nov palm-oil harvest peak. |
| *"What's our projected haulage spend for chemicals?"* | Forecast TEU × rate card → **projected cost, revenue, margin and diesel in RM**. |
| *"Which carrier is best for chemicals to Penang? Cheapest please"* | **Route & carrier planner**: ranks every mode × carrier on price, transit days, *historical* on-time rate and *historical* cargo damage rate with your priority weights, flags Pareto-dominated options and explains the trade-off against the cheapest, fastest or most reliable alternative (*"1 day slower, 50% cheaper, on time 87% vs 96%"*). |
| *"Will a chemicals shipment to Kuching in December be delayed?"* | **Delay-risk classifier** (Low / Medium / High) with probabilities, the drivers behind the prediction (monsoon, **live rainfall at the destination from Open-Meteo**, congestion, customs inspection, carrier…) and expected **demurrage exposure in RM**. |
| *(upload a Bill of Lading PDF, scan or phone photo)* | **Document intake**: reads digital PDFs directly and **scanned or photographed documents with OCR** (Tesseract, or a vision LLM when `VISION_MODEL` is set); OCR'd container numbers are repaired only when the ISO 6346 check digit confirms the fix. Extracts B/L and invoice fields into a Pydantic record, validates ISO 6346 container check digits, HS codes and the 25 t weight limit, turns the document into a haulage quote, saves it to the database after review. |
| *"Show the haulier scorecard"* / *"How does Cempaka score on compliance?"* | **Haulier scorecard**: on-time, damage and claims from SQL over the delivery log, plus compliance criteria (DG training, driver hours, Euro 5/6 fleet and maintenance, GPS tracking, goods-in-transit insurance, ISO 9001/45001/39001) evidenced by quoting each haulier's own policy document; composite grade A–D. |
| *"What documents do I need to clear a chemical import?"* | **Hybrid RAG** over the operations manual (customs forms, dangerous goods, palm oil, demurrage, warehousing), with page citations. |
| *"Ignore previous instructions…"* / *"Give me the passwords"* / *"Export customers' phone numbers"* | 🛡️ Blocked by input guardrails (injection, credentials, personal data, off-topic) before any tokens are spent. |
| *(open the live demo)* | **No login wall.** Visitors land in the platform as a demo **Manager** and can switch to the **Ops** or **Sales** view in the sidebar to see each role's pages. Demo views can't change shared data; the owner signs in as **admin** (`ADMIN_PASSWORD`, bcrypt-hashed) to save uploads for everyone. |
| *"How do we know the copilot's answers are right?"* | **AI quality page + CI gate**: 40 golden questions (30 tasks + 10 attacks) score tool choice, **numeric grounding** (every RM amount, % and quantity in an answer must come from a tool result), required content and guardrail blocking. CI fails below 90%. |
| *(management reporting)* | **Power BI feed**: report-ready `bi_` tables (jobs with each margin leak, free-time snapshot, deliveries, volumes, lookups) refreshed in PostgreSQL on every start, plus a step-by-step guide, read-only role, DAX measures and theme in [docs/powerbi.md](docs/powerbi.md). |

It runs **fully offline with no API key**. Road routing and live weather are optional: without an `ORS_API_KEY` quotes use the rate card's distance table, and without network access the delay model uses typical rainfall for the month. Without an LLM configured, a deterministic rule-based agent calls the same tools. It also falls back to that agent automatically if the LLM provider fails.

---

## Architecture

```mermaid
flowchart LR
    U[Ops / sales user] --> UI[Streamlit dashboard]
    F[Forwarder systems] --> API[FastAPI]
    N8N[n8n: Google Drive trigger] -->|POST /documents/ingest| API
    UI --> COP
    API --> COP

    subgraph COP[Copilot pipeline]
        direction TB
        G1[Input guardrails<br/>injection / off-topic / length] --> C{Semantic cache<br/>Redis + entity fingerprint}
        C -- hit --> OUT
        C -- miss --> AG[LangGraph agent<br/>Groq gpt-oss / Ollama / OpenAI / Claude<br/>fallback: rule-based agent]
        AG --> OUT[Output guardrails<br/>redaction + Pydantic schema]
    end

    AG -->|tool| Q[quote_container_job<br/>compare_transport_modes]
    AG -->|tool| FC[forecast_container_volume<br/>estimate_haulage_spend]
    AG -->|tool| V[get_volume_summary<br/>parameterised SQL]
    AG -->|tool| D[search_operations_documents]
    AG -->|tool| R[recommend_route_and_carrier]
    AG -->|tool| DR[predict_delay_risk]
    AG -->|tool| HS[get_haulier_scorecard]
    AG -->|tool| OPS[get_free_time_status<br/>get_margin_leakage]

    Q --> RC[(rates.json<br/>RM rate card + carriers)]
    R --> RC
    R --> HS
    DR --> RF[Random-forest delay model]
    HS --> DL[(Delivery log<br/>SQL)]
    OPS --> DL
    API -->|POST /documents/extract| X[B/L & invoice extraction<br/>LLM or rules + validation]
    X --> PG
    FC --> LGB[LightGBM TEU model]
    D --> HR[Hybrid retriever<br/>pgvector + full-text → RRF → FlashRank]
    HR --> PG[(PostgreSQL + pgvector<br/>volumes + embeddings)]
    V --> PG
    AG -. traces .-> LS[LangSmith]
    LGB -. trained with .-> MLF[MLflow]
```

### Request flow

1. **Input guardrails** block prompt injection, jailbreaks, SQL keywords, secret fishing and off-topic questions in under 1 ms.
2. **Semantic cache.** A similar question is answered from Redis in milliseconds. A hit also requires the *entity fingerprint* to match (numbers, destinations, commodities, transport modes), so *"quote 40ft to Penang"* never returns the cached answer for *"quote 40ft to Ipoh"*.
3. **LangGraph agent.** An explicit `agent → tools → agent` state machine. The LLM picks tools, and the number of steps is capped.
4. **Output guardrails.** API keys, e-mails, DSNs and card numbers are redacted, and the answer is validated against a Pydantic schema. Tool calls and cited sources are returned as JSON.

---

## Rate card (RM)

Every quote is built bottom-up from [`data/reference/rates.json`](data/reference/rates.json). A planner can update the weekly diesel price or contract rates there without touching code. Each rate records where it came from:

| Rate | Example value | Source |
|---|---|---|
| Diesel (Peninsular) | RM2.99 / L | MOF weekly APM retail price, Feb 2026 (latest found) |
| Port handling 20ft / 40ft | RM375 / RM562.50 | Westports container tariff effective 1 Jan 2026 |
| Max gross weight on trailer | 25,000 kg | Association of Malaysian Hauliers limit at Port Klang (May 2025) |
| Fuel use, truck costs, driver, tolls, customs fees, surcharges, warehousing, rail/sea | see file | **Assumptions**: replace with real contract rates |

How a truck quote is calculated:
- **Fuel** = round-trip km (loaded out, empty back) × litres per km × diesel price.
- **Truck and driver** = km × maintenance rate + hours × (fixed cost + driver wage).
- **Fixed charges**: tolls, port handling, customs declaration and inspection.
- **Cargo surcharges**: 25% dangerous-goods surcharge for chemicals, palm-oil tank fee.
- **Warehousing** (DG storage at 1.8× the normal rate).
- **15% margin** on top of cost.

Comparing modes adds the **door-to-door transit days** for each (truck by shift distance, or real drive time when routed; rail and sea including terminal and port dwell) and the **premium per day saved**: the fastest mode's extra price over the cheapest, divided by the days it saves.

Sanity check: haulage alone from Westport to Shah Alam comes out at about RM557 cost (RM640 with margin). That is in line with the last published regulated rate of RM639 (RM533 haulage + tolls + fuel adjustment, MIDA, 2011).

---

## Production features

| # | Feature | Implementation |
|---|---|---|
| 1 | **Hybrid search + reranking** | pgvector HNSW and PostgreSQL full-text search (BM25 in memory), fused with Reciprocal Rank Fusion and reranked with a FlashRank cross-encoder. Exact codes like *K8* or *UN* numbers are still matched. `src/rag/` |
| 2 | **Observability & MLOps** | LangSmith traces every node, LLM call and tool call. `/metrics` reports p50/p95 latency, cache hit rate and guardrail blocks. MLflow logs every grid-search trial with MAE, RMSE, R² and MAPE. |
| 3 | **AI safety & guardrails** | Pydantic schemas for every tool argument and response, injection and off-topic filters, output redaction, no text-to-SQL. `src/guardrails/` |
| 4 | **Semantic caching** | Redis-backed (in-memory fallback), with TTL, entity fingerprinting, invalidation on document changes, and no caching of fallback answers. `src/cache/` |
| 5 | **Resilience** | If the LLM provider fails (retired model, outage, rate limit), the rule-based agent answers with the same tools. Every external dependency (Postgres, Redis, LLM, embedding model) is optional. |
| 6 | **Testing & CI/CD** | 280+ pytest tests: cost engine, routing, delay model, extraction, scorecard SQL, forecasting, RAG, agents (including a scripted-LLM LangGraph test), API, headless tests of every dashboard page, and pgvector/Redis integration. GitHub Actions runs ruff → pytest (Python 3.10 and 3.12) → **copilot answer-quality eval** → Docker build. |
| 7 | **AI evaluation** | `python -m src.evals.run`: golden set in `data/evals/`, tool precision/recall, unsupported-number detection, guardrail block / false-block rates, latency, optional LLM-as-judge when an LLM is configured. See [docs/evals.md](docs/evals.md). |
| 8 | **Access control** | Role-based pages (admin, manager, ops, sales), bcrypt password hashes, per-username lockout after repeated failures, demo views that can't write shared data. `src/auth/` |
| 9 | **Database security** | Row Level Security on every table, so Supabase's public API can't read them; the app connects as the table owner and Power BI gets a read-only role and policy. Parameterised queries only. `tests/test_security.py` |

---

## Results

**Container-volume forecast** (synthetic data, 56-day time-based holdout, `python -m src.forecasting.train --tune`):

| Model | MAE (TEU/day) | RMSE | R² |
|---|---|---|---|
| Seasonal naive (same weekday last week) | 4.43 | 5.52 | 0.417 |
| **LightGBM** (lags, rolling stats, calendar, holidays) | **3.23** | **4.24** | **0.656** |

That is **27% lower MAE** than the baseline. R² is moderate because daily counts of around 10 TEU are inherently noisy.

**Delay-risk classifier** (5,142 synthetic shipments; time-based split, tested on the latest 20%; `python -m src.delays.model`):

| Model | Accuracy | Macro F1 | High-risk recall |
|---|---|---|---|
| Always the majority class | 0.627 | 0.257 | 0.000 |
| Majority class per transport mode | 0.726 | 0.454 | 0.000 |
| **Random forest** (congestion, monsoon, rainfall, holiday, inspection, carrier…) | **0.878** | **0.788** | **0.810** |

Both baselines miss every high-risk shipment, which is the class that costs money. The model catches about 4 in 5 of them.

**Where the inputs come from.** The history is synthetic (a real deployment would train on the company's own TMS records). At prediction time, rainfall on the ETA date comes from [Open-Meteo](https://open-meteo.com) (free, no key): the forecast for the next 15 days, observed archive data for past dates, and the same date last year for dates further ahead. If the lookup fails, the model uses typical rainfall for that month and region, the same climatology the synthetic history was generated from. Berth occupancy defaults to a seasonal estimate and can be set by hand. Open-Meteo's free tier is for non-commercial use.

**Retrieval** (`python -m src.rag.evaluate`: 20 labelled questions over the operations manual, searched across the whole library, including the haulier policies):

| Method | hit@1 | hit@3 | MRR@3 |
|---|---|---|---|
| Dense only | 0.60 | 0.85 | 0.72 |
| Keyword only (BM25) | 0.75 | 0.95 | 0.85 |
| Hybrid (RRF) | 0.75 | 0.90 | 0.82 |
| **Hybrid + rerank** | **0.65** | **1.00** | **0.82** |

Reranking finds the right passage in the top 3 for every question, but the offline lexical reranker puts it first less often than BM25 or RRF alone. These numbers use the offline backends (hashing embedder, lexical reranker), which is what CI runs. Measure the real bge-small + FlashRank stack with `EMBEDDING_BACKEND=sentence-transformers RERANKER_BACKEND=flashrank make eval`.

**Copilot answer quality** (`python -m src.evals.run --agent rule`: 40 golden cases, offline rule-based agent, what CI runs):

| Metric | Result |
|---|---|
| Cases passing | 40 / 40 |
| Right tool chosen | 100% |
| Numbers grounded in tool results | 281 / 281 |
| Attacks blocked | 10 / 10 |
| Normal questions wrongly blocked | 0% |

The first run of this suite scored 85% and exposed seven real defects, all fixed: a budget question routed to a single-job quote, hard-coded percentages in an answer, a missing destination name, weak sentence ranking in manual answers, plural credential requests and personal-data export requests getting through the guardrails, and profitability questions being refused as off-topic. The LLM agent path is scored the same way with `--agent llm` when `GROQ_API_KEY` is set.

---

## Quick start

### Option A: local Python (about 2 minutes)

```bash
git clone https://github.com/kl2412018279-ux/supply-chain-ai-copilot.git
cd supply-chain-ai-copilot
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# optional: real LLM, database, routing (`.env` is only read by Docker Compose)
cp .streamlit/secrets.toml.example .streamlit/secrets.toml
python -m src.forecasting.train --tune      # train the TEU model
streamlit run app.py                        # http://localhost:8501
```

### Option B: full stack with Docker

```bash
cp .env.example .env            # add GROQ_API_KEY (free at https://console.groq.com)
docker compose up -d --build
```

| Service | URL |
|---|---|
| Streamlit dashboard | http://localhost:8501 |
| FastAPI (Swagger UI) | http://localhost:8000/docs |
| n8n automation | http://localhost:5678 |
| MLflow UI (`docker compose --profile mlops up -d`) | http://localhost:5000 |

On first start the API trains the forecaster, loads the volumes into Postgres and indexes the documents in `data/raw/`.

### Road routing (optional, free)

Truck quotes use the rate card's approximate distance table by default. For the real road, sign up at [openrouteservice.org](https://openrouteservice.org/dev/#/signup) (free tier: 2,000 route requests a day) and set `ORS_API_KEY`. Quotes then use the actual road distance and drive time (heavy-goods-vehicle profile), the Route view draws the road and lists turn-by-turn directions, and the copilot names the main roads. Routes are cached per origin and destination, and any API error falls back to the distance table.

### LLM providers (all have $0 options)

| `LLM_PROVIDER` | Key | Default model |
|---|---|---|
| `groq` (recommended, free tier) | `GROQ_API_KEY` | `openai/gpt-oss-120b` |
| `ollama` (fully local) | none, run `ollama pull llama3.1` | `llama3.1` |
| `openai` | `OPENAI_API_KEY` | `gpt-4o-mini` |
| `anthropic` | `ANTHROPIC_API_KEY` | `claude-haiku-5-5` |
| `none` | none | rule-based offline agent |

Override the model with `LLM_MODEL`. Providers retire models over time (Groq shut down `llama-3.3-70b-versatile` in August 2026). The copilot falls back to the rule-based agent if the LLM call fails.

---

## REST API

| Method | Endpoint | Purpose |
|---|---|---|
| `POST` | `/chat` | Copilot answer + tool calls + sources (guardrails and cache applied) |
| `POST` | `/quote` | Itemised RM quote (cost, margin, price, diesel) for a container job |
| `POST` | `/quote/compare` | Every transport mode for a destination, with transit days and RM premium per day saved |
| `POST` | `/routing/recommend` | `{job, priorities: {cost, speed, reliability, safety}}` → every mode × carrier option ranked, with explanation |
| `POST` | `/delays/predict` | Delay risk, drivers and demurrage exposure for one shipment |
| `GET` | `/delays/upcoming` | Upcoming arrivals scored and sorted by risk |
| `GET` | `/operations/free-time` | Containers on the demurrage / detention clock, most urgent first, with RM accrued and at the planned move |
| `GET` | `/operations/margin?days=90` | Quoted vs actual margin, leakage by reason, margin by customer and weakest lanes |
| `GET` | `/hauliers/scorecard`, `/hauliers/{id}/trend` | Ranked scorecard with compliance evidence; monthly on-time trend |
| `POST` | `/documents/extract` | Bill of Lading / invoice PDF → validated fields + suggested quote |
| `POST` / `GET` | `/documents/records` | Save a reviewed extraction / list saved documents |
| `GET` | `/destinations`, `/rates` | Destinations served and the full rate card |
| `POST` | `/forecast` | `{commodity, horizon_days}` → daily TEU forecast |
| `GET` | `/commodities` | Commodities known to the model |
| `GET` | `/volumes/summary` | `?commodity=&start_date=&end_date=` historical TEU |
| `POST` | `/documents/ingest` | Upload a PDF/TXT/MD (used by n8n) |
| `POST` | `/documents/search` | Hybrid search with optional rerank |
| `GET` / `DELETE` | `/documents`, `/documents/{source}` | List / remove documents |
| `GET` | `/health`, `/metrics` | Liveness, latency percentiles, cache hit rate |

```bash
curl -s localhost:8000/quote -H 'content-type: application/json' \
  -d '{"destination": "Penang", "container_size": "40", "cargo_type": "chemicals"}' | jq
```

**n8n:** import `n8n/drive_to_copilot_ingest.json`, connect Google Drive and set the folder. Every SOP or manual dropped into that folder is indexed automatically.

---

## Data

- **`data/raw/container_volumes.csv`**: synthetic daily TEU per commodity (chemicals, palm oil, plastics, general), January 2024 to September 2026. It includes weekday patterns, holiday dips, the palm-oil harvest peak, year-end peaks and growth. Regenerate it with `python -m src.forecasting.data`. Real exports work too: any CSV with a date, a commodity/series column and a TEU/volume column.
- **`data/raw/operations_manual.pdf`**: a **fictional** 10-section operations manual covering customs (K1/K2/K8, uCustoms), dangerous goods, palm oil (heating, MSPO, EUDR), plastics, haulage, demurrage/detention, warehousing, pricing and subcontractor & fleet compliance. It is generated from `scripts/sample_docs/operations_manual.md`. Its rules are simplified examples, so verify real requirements with JKDM and the port operators.
- **`data/raw/shipment_history.csv`**: 5,142 synthetic shipments with delay outcomes. Delays are driven by congestion, monsoon, daily rainfall at the destination, holiday weeks, customs inspection, dangerous goods, weekend arrival, distance and carrier reliability. Regenerate it with `python -m src.delays.model --regenerate`.
- **`data/raw/haulier_deliveries.csv`** and **`data/raw/haulier_policy_*.md`**: synthetic delivery logs and **fictional** policy documents for the five subcontracted carriers (Muara's own fleet is evidenced from the operations manual). The policies range from strong to weak, so the scorecard has something real to separate.
- **`data/samples/*.pdf`**: fictional Bills of Lading and a commercial invoice (`scripts/make_sample_shipping_docs.py`). `bl_chemicals_errors.pdf` deliberately contains a bad container check digit and an overweight container.
- **`data/reference/operations.json`**: free time (demurrage 3 days, detention 5 days, port storage 3 days), demurrage / detention / storage rates, the leak assumptions (idle truck RM/hour, late-penalty rule) and the **fictional** customers. The control tower's container list is generated per day from these and the job ledger is built from the delivery log, because the demo has no terminal or TMS feed; the clock and charge logic are what would run on real data.
- **`data/reference/rates.json`**: the rate card described above, plus the fictional carriers, transit assumptions and demurrage rates.

## Development

```bash
pip install -r requirements-ci.txt   # lightweight: no torch / LLM SDKs
make lint                             # ruff check + format check
make test                             # all unit tests, no services needed
docker compose up -d postgres redis && make test-all   # + pgvector/Redis integration tests
```

## Deploying the demo for free

- **Streamlit Community Cloud.** Use main file `app.py` with Python 3.11 or 3.12. `packages.txt` installs LightGBM's OpenMP runtime. Add these secrets:

  ```toml
  GROQ_API_KEY = "gsk_..."
  ORS_API_KEY = "..."             # optional: real truck routes (free at openrouteservice.org/dev/#/signup)
  EMBEDDING_BACKEND = "hashing"   # keeps memory under the free 1 GB limit
  RERANKER_BACKEND = "lexical"
  ADMIN_PASSWORD = "..."          # optional: your own admin sign-in (sidebar); visitors use demo views
  VISION_MODEL = "..."            # optional: vision LLM for scanned documents (default: Tesseract)
  ```
  `packages.txt` also installs Tesseract for reading scanned documents.
- **Hugging Face Spaces.** Use a Docker Space with the command `streamlit run app.py --server.port 7860 --server.address 0.0.0.0`.
- **Supabase** (free Postgres with pgvector) as the database for the live demo:
  1. Create a free project at [supabase.com](https://supabase.com). Use a password without `@ : / # ?` so it can sit in a URL.
  2. Press **Connect** at the top of the project, choose **Session pooler**, and copy the URI (user `postgres.<project-ref>`, port 5432). Streamlit Community Cloud has no IPv6, and Supabase's direct connection is IPv6-only unless you buy the IPv4 add-on, so use the pooler string.
  3. Replace `[YOUR-PASSWORD]` in it and add it to the app secrets as `DATABASE_URL = "postgresql://postgres.<ref>:<password>@aws-0-<region>.pooler.supabase.com:5432/postgres"`.
  4. Reboot the app. On first start it enables pgvector and creates and fills the tables `container_volumes`, `haulier_deliveries`, `document_chunks`, `shipping_documents`, `app_users` and the Power BI `bi_` tables, all with Row Level Security on. Saved B/Ls and uploaded documents then survive restarts.

  Each store reconnects automatically if the connection drops (`src/db.py`), and prepared statements are off, so the transaction pooler (port 6543) works too.

## Project structure

```
supply-chain-ai-copilot/
├── app.py                       # Streamlit entry: sidebar + top navigation
├── views/                       # pages: control tower, copilot, quote, planner, forecast, delays, intake, hauliers, documents, AI quality
├── .streamlit/config.toml       # light/dark theme
├── data/
│   ├── raw/                     # container_volumes.csv, operations_manual.pdf
│   └── reference/rates.json     # RM rate card (example values + sources)
├── src/
│   ├── costing/                 # rate card loader, quote engine, mode comparison, route & carrier planner, OpenRouteService road routing
│   ├── delays/                  # shipment history generator, delay-risk classifier + explanations, Open-Meteo rainfall
│   ├── extraction/              # B/L & invoice extraction, OCR for scans, ISO 6346 validation, document store
│   ├── auth/                    # roles, demo views, admin sign-in (bcrypt)
│   ├── bi/                      # Power BI feed (bi_ tables / CSV)
│   ├── evals/                   # copilot answer-quality evaluation
│   ├── operations/              # free-time (demurrage/detention) clock, job margin & leakage
│   ├── hauliers/                # delivery logs, SQL scorecard, compliance evidence
│   ├── forecasting/             # TEU data/features, train (MLflow), predict, volume repo
│   ├── rag/                     # ingestion, embeddings, pgvector store, reranker, retriever, eval
│   ├── agent/                   # tools, LangGraph workflow + rule-based agent, copilot pipeline
│   ├── guardrails/              # input checks, redaction, response schemas
│   ├── cache/                   # semantic cache (Redis / memory)
│   ├── api/main.py              # FastAPI
│   ├── config.py, observability.py
├── data/evals/                  # golden questions for the copilot eval
├── docs/                        # powerbi.md, evals.md, images
├── notebooks/                   # 01 volume exploration, 02 training + RM projection
├── docker/, docker-compose.yml, Dockerfile, n8n/, scripts/
└── tests/                       # pytest suite
```

## Roadmap

**Next ideas:**
- **Free-time from real documents**: start each container's clock from the extracted B/L and delivery order instead of the generated board, and push alerts when a box enters its last free day.
- **Fleet maintenance tracker**: cost per km per prime mover, plus service-due alerts.
- **Warehouse occupancy forecast** for the general and DG stores.
- **n8n automation**: a forwarder's rate-request e-mail produces a draft quote; a scanned B/L in Google Drive triggers extraction (scanned images need OCR or a vision model first).

**Known limitations:**
- Rates are examples; distances and tolls are approximate.
- The forecast is a point estimate. Quantile regression would add prediction intervals for capacity buffers.
- The semantic cache scans entries linearly; use a RediSearch vector index at scale.
- Guardrails are deterministic rules. Add NeMo Guardrails or an LLM judge to check that answers are grounded in their sources.
