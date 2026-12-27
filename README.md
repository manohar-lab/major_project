# Dynamic Cloud Failure Detection and QoS-Aware Service Reselection

> **Local Simulation Disclaimer:** This project is a **deterministic, local, synthetic cloud simulation prototype** built for final-year academic demonstration and viva evaluation. It does **not** connect to AWS, Azure, Google Cloud, or any live provider APIs, and does not manage production traffic or virtual machine migrations. All service metrics are illustrative synthetic inputs.

## 1. Problem Statement
Modern cloud applications depend on reliable compute and storage services whose latency, availability, reliability, and cost can fluctuate dynamically. Static service selection leaves applications exposed to SLA violations and outages, while naive QoS-only reselection can pick SLA-violating services or cause excessive **service flapping** during minor performance jitter.

## 2. Objectives
1. Maintain a deterministic service registry for **Compute** and **Storage** services with immutable baseline normalization bounds.
2. Perform **constraint-first SLA eligibility checking** before ranking candidates.
3. Compute transparent, weighted **QoS utility scores** using min-max baseline normalization.
4. Monitor services periodically across four health states: `HEALTHY`, `DEGRADED`, `CRITICAL`, and `DOWN`.
5. Prevent service flapping using **hysteresis threshold** (`0.05`) and **cooldown** (`2 cycles`) while **bypassing both during emergencies**.
6. Support validated **manual overrides** with automatic emergency revocation if a manually selected service becomes unsafe.
7. Provide full **explainability**, **audit trail export**, **interactive fault injection**, and **reproducible Chapter 7 experiments**.

## 3. Architecture & Modules

```text
Service Registry (Immutable Baselines)
        ↓
QoS Evaluation (Weighted Min-Max Utility)
        ↓
SLA Eligibility (Constraint-First Hard Rules)
        ↓
Deterministic Candidate Ranking
        ↓
Hysteresis / Cooldown or Emergency Bypass
        ↓
Active Service Selection & Manual Override Safety
        ↓
Periodic Monitoring, Explainability & Audit Log
```

| Module | Purpose |
|---|---|
| `src/service_registry.py` | `CloudService` model, Compute/Storage catalog, immutable baseline bounds, copy-safe CRUD, restore & reset |
| `src/qos_evaluator.py` | Direction-aware min-max normalization, safe zero-width handling, weight normalization with equal-weight fallback, formula generation |
| `src/sla_config.py` | Hard SLA thresholds (`max_latency=100 ms`, `min_availability=99.0%`, `min_reliability=99.0%`), operational check, multi-violation reporting |
| `src/hysteresis_config.py` | Hysteresis threshold (`0.05`), cooldown tracking, and emergency bypass decision logic |
| `src/monitoring_config.py` | `HealthState` enum and degradation warning tolerances (`1.2×` baseline latency warning) |
| `src/monitoring_engine.py` | Thread-safe periodic monitor, priority classification (`DOWN > CRITICAL > DEGRADED > HEALTHY`), deduplicated transition log |
| `src/override_manager.py` | `AUTOMATIC` / `MANUAL_OVERRIDE` modes, pre-validation, category checks, automatic emergency revocation |
| `src/failure_simulator.py` | Controlled synthetic latency spikes, availability drops, optional reliability drops, outages, restoration, global reset |
| `src/recommendation_engine.py` | Full 14-step recommendation & reselection pipeline isolated per category |
| `src/explainability.py` | Dynamic plain-language explanations and step-by-step mathematical QoS breakdowns |
| `src/analytics.py` | Deduplicated audit trail, candidate ranking tables, and CSV export helpers |
| `experiments/run_research_experiments.py` | Seed-42 reproducible experimental suite generating all 4 CSV files |
| `app.py` | Interactive 9-tab Streamlit Cloud Operations Dashboard |

## 4. Technology Stack
- Python 3.11+
- Streamlit
- Pandas & NumPy
- Plotly
- Pytest
- psutil

No paid APIs, cloud accounts, GPUs, or internet access are required after installation.

## 5. Installation & Launch (Windows PowerShell)

```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.venv\Scripts\Activate.ps1

# Fallback if PowerShell blocks script activation:
# Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass; .venv\Scripts\Activate.ps1

# 2. Install dependencies
python -m pip install -r requirements.txt

# 3. Launch the interactive dashboard
python -m streamlit run app.py
```

### Run Automated Tests
```powershell
pytest -v
```

### Run Reproducible Research Experiments
```powershell
python experiments/run_research_experiments.py
```

## 6. Core Mathematical Methodology

### Min-Max Baseline Normalization
Immutable bounds are computed once per category and per metric at initialization (never recalculated after fault injection):

- **Latency & Cost (lower is better):**
  `normalized = (baseline_max - current) / (baseline_max - baseline_min)`
- **Availability & Reliability (higher is better):**
  `normalized = (current - baseline_min) / (baseline_max - baseline_min)`

Normalized values are clamped to `[0.0, 1.0]`. Zero-width ranges return `1.0` if the value meets/beats the baseline in the preferred direction, and `0.0` otherwise.

### Weighted QoS Utility Score
```text
QoS Score = w_latency * norm_latency
          + w_cost * norm_cost
          + w_availability * norm_availability
          + w_reliability * norm_reliability
```
Default weights: `0.30, 0.15, 0.30, 0.25` (normalized to sum to `1.0`; if all supplied weights are zero, equal weights `0.25` are used).

### Constraint-First SLA Eligibility
```text
Eligible = operational_status
           AND latency <= max_latency
           AND availability >= min_availability
           AND reliability >= min_reliability
```
Cost participates strictly in QoS scoring and is **not** a hard SLA constraint. If all candidates are ineligible, the system returns `NO_ELIGIBLE_SERVICE` and never activates an unsafe service.

### Hysteresis & Emergency Failover
- **Normal case (active service operational & SLA-compliant):** switch only if `alternative_score - current_score >= threshold (0.05)` AND cooldown (`2 cycles`) has elapsed. Equal scores never switch.
- **Emergency case (active service unavailable or violates hard SLA):** bypass both hysteresis threshold and cooldown immediately and pick the highest-ranked eligible alternative.

### Health Classification Priority
1. `DOWN` — operationally unavailable
2. `CRITICAL` — operational, but violates ≥ 1 hard SLA constraint
3. `DEGRADED` — operational & SLA-compliant, but breaches baseline warning tolerance (e.g., latency `> 1.2×` baseline)
4. `HEALTHY` — otherwise

### Manual Override Safety
Manual selections are validated for existence, matching category, operational status, and hard SLA compliance. If an active manually overridden service later fails or violates an SLA, the override is **automatically revoked** and emergency reselection triggers immediately.

## 7. Dashboard Sections
1. **Overview** — KPI cards, active service card, candidate cards, workflow pipeline, and 1-click Live Demo Scenarios.
2. **Service Registry** — Filter, search, sort, baseline vs runtime toggle, rejection reasons, CSV export.
3. **Periodic Monitoring** — Start/Pause auto-monitoring (`st.fragment`), single-cycle trigger, 4 health cards, donut chart, latency/availability history, deduplicated transition log.
4. **QoS & SLA** — Normalized weights, hard SLA status, per-service breakdown, grouped QoS & stacked contribution charts, expandable formula.
5. **Failure Simulation** — Live fault injection panel, `SIMULATE ACTIVE SERVICE FAILURE` shortcut, Before/After table, dynamic emergency banner, live timeline.
6. **Recommendation** — Decision banner, hysteresis/cooldown metrics, separate Eligible & Rejected ranking tables, CSV export.
7. **Manual Override** — Pre-validation feedback, safe apply/reject, emergency revocation alert, `Return to Automatic Mode`.
8. **Explainability & Audit** — Dynamic plain-language explanation, mathematical breakdown, SLA checks, filterable audit log, CSV export.
9. **Experimental Results** — Run all/individual experiments, separate display of **Report Reference** vs **Locally Reproduced** results, interactive Plotly charts, CSV downloads.

## 8. Live Demo Scenarios (Tab 1: Overview)
- **Demo 1 — Normal Operation**: Baseline selection of `Compute-Alpha`.
- **Demo 2 — Latency Degradation**: Injects `145 ms` latency into active service, detects `CRITICAL`, executes emergency failover.
- **Demo 3 — Complete Cloud Failure**: Injects complete outage into active service, detects `DOWN`, bypasses hysteresis/cooldown, fails over to `Compute-Beta`.
- **Demo 4 — Hysteresis Protection**: Small alternative QoS advantage (`< 0.05`) retains current service.
- **Demo 5 — Manual Override Safety**: Manually selects `Compute-Beta`, injects outage, automatically revokes override, switches safely.
- **Demo 6 — No Eligible Service**: Makes all Compute candidates ineligible, displays explicit `NO ELIGIBLE SERVICE AVAILABLE`.

## 9. Assumptions, Limitations & Reference Comparison
- **Missing PDF Attachment Note:** No PDF file was present in the workspace or upload directory during generation. This implementation faithfully follows every specification, formula, module layout, threshold, and experimental methodology supplied in the project prompt, and uses documented illustrative synthetic service metrics (`CMP-01`–`CMP-04`, `STR-01`–`STR-04`).
- **Experimental Reference Values:** Report reference figures (e.g., Baseline Table and ~`17.71 ms` 1,000-node latency) are displayed strictly for comparison in a separate panel. All CSV files inside `experiments/` contain **actual newly measured local results** generated with seed `42`.
- **Scalability Note:** Runtime latency scales linearly with candidate count; exact milliseconds vary with CPU, OS, and Python version.
- **Single-User Local Prototype:** Designed for local demonstration on a Windows laptop without external databases or live telemetry agents.

## 10. Troubleshooting
- **`streamlit` not recognized:** Run `python -m streamlit run app.py`.
- **`pytest` import errors:** Ensure you run from the project root directory (where `tests/conftest.py` resides).
- **PowerShell activation blocked:** Use `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` before activating `.venv`.
