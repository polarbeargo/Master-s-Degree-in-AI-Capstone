# Building Energy and HVAC Operations Assistant

This read-only capstone prototype integrates statistical analysis,
machine-learning forecasting, deterministic safety policy, and **LLM-led
evidence orchestration**. It adapts methods from the prior statistical-analysis,
applied-ML, and agentic-workflow projects; it does not reuse their datasets or
trained models. See the [design document](technical%20design%20document.md)
for the architecture, evaluation, and boundaries.

The runnable demo and scenario evaluation now use historical public data from
the Building Data Genome Project 2 (BDG2) and UCI Appliances Energy Prediction.
The sources are processed separately, with source-specific units and sensor
limitations preserved. See the [dataset provenance and scope](data/real_world/README.md).

## Official source downloads

- BDG2 [electricity meter CSV (174 MB)](https://media.githubusercontent.com/media/buds-lab/building-data-genome-project-2/9b97ccbe90096aff42ed4fd6493bf7ae692d7118/data/meters/raw/electricity.csv)
- BDG2 [weather CSV](https://media.githubusercontent.com/media/buds-lab/building-data-genome-project-2/9b97ccbe90096aff42ed4fd6493bf7ae692d7118/data/weather/weather.csv)
- BDG2 [building metadata CSV](https://media.githubusercontent.com/media/buds-lab/building-data-genome-project-2/9b97ccbe90096aff42ed4fd6493bf7ae692d7118/data/metadata/metadata.csv)
- UCI [Appliances Energy Prediction ZIP](https://archive.ics.uci.edu/static/public/374/appliances+energy+prediction.zip)

The bundled extracts are used by default. If any source file is missing, the
loader downloads the official data, verifies its SHA-256 checksum, and rebuilds
only the required extracts. A first recovery can transfer about 206 MB; the
large BDG2 meter file is processed into the selected Panther office series and
is not retained as a second copy.

## Run

From this directory, create an environment and install the pinned packages
(the freeze was generated with Python 3.13.5):

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Set `OPENAI_API_KEY` in your environment for the Vocareum-compatible service,
or supply a local dotenv file explicitly. Environment variables take precedence;
no other project's dotenv file is automatically loaded. Never commit or share
credentials.

```bash
python energy_hvac_prototype.py
python energy_hvac_prototype.py --env-file /path/to/local.env --output demo_output.json
python evaluate_scenarios.py --output evaluation_results.json
python energy_hvac_prototype.py --policy-only
python evaluate_scenarios.py --policy-only
python -m unittest -v
```

By default, both workflows use an LLM for eligible assessments. Evidence from
the selected public-data replay, its source attribution, and derived statistics
are sent to `https://openai.vocareum.com/v1` using `gpt-4o-mini`, which may
incur provider usage. Use `--policy-only` to run the deterministic policy
without an API key or model call; eligible synthesis is explicitly reported as
`skipped`, not as a completed review. This mode still needs internet access
only if one or more bundled data files are missing. The replay uses historical
timestamps and is not a live building assessment. If the evidence-ID selection
has the wrong type or count, contains non-string IDs, or contains duplicates,
the workflow retries once with validation feedback and re-reads all three
evidence sources. This can incur extra provider usage. The retry must pass the
same checks; `selection_retry_count` records whether it was needed.

Missing credentials, provider errors, incomplete tool use, unsupported IDs,
other invalid output, or an evidence selection still invalid after the retry
are reported as `llm_orchestration.status: failed`. The policy status and action
remain available, but the synthesis is incomplete. Both commands print their
results and write JSON only when `--output` is supplied; they exit nonzero on
LLM failures. Stale or unusable latest readings are blocked before model creation
or invocation. Tests use an offline mock transport and require no key.
The bundled public records are used by default. Do not add private building or
occupant data without appropriate authorization, privacy review, and safeguards.

## Architecture

```mermaid
flowchart LR
    BDG2["BDG2 meter + matching weather"] --> QA["Source-specific hourly preparation"]
    UCI["UCI 10-minute residence observations"] --> QA
    QA --> STATS["Descriptive statistics"]
    QA --> FORECAST["Chronological forecast and residual calibration"]
    FORECAST --> ASSESS["Latest assessment"]
    QA --> ASSESS
    ASSESS --> POLICY["Deterministic safety policy"]
    POLICY -->|blocked| BLOCK["Withhold review; no model call"]
    POLICY -->|eligible| AGENT["LLM operations agent"]
    AGENT -->|read-only tools| EVIDENCE["Assessment, statistics, forecast metrics"]
    EVIDENCE --> AGENT
    AGENT --> VALIDATE["Validate relation, evidence IDs and missing context"]
    VALIDATE -->|valid| REVIEW["Sourced packet + policy action + proxy scores"]
    VALIDATE -->|invalid ID shape, count, or duplicates; first attempt| RETRY["Retry once with feedback; re-read sources"]
    RETRY --> AGENT
    VALIDATE -->|other invalid output or retry fails| FAIL["Synthesis failed; policy retained"]
    REVIEW --> HUMAN["Human review; in-memory audit"]
```

`BuildingOperationsAgent` invokes a `smolagents.ToolCallingAgent` for eligible
data. The agent must read the assessment, descriptive statistics, and forecast
metrics, then return a structured alert relation, four to ten source-backed
evidence IDs, and one to four unavailable-context IDs. The code checks the
relation against the deterministic signal flags, warns and scores a mismatch
without changing the deterministic result, and resolves selected IDs to source
values. It explains observed versus expected energy and the calibrated limit.
Comfort is assessed only when the sensor and policy are explicitly eligible;
BDG2 has no indoor sensor, and UCI's kitchen-temperature signal is context only.

Each packet is scored against a deterministic reference. Accuracy combines
signal-relation agreement, source integrity, and missing-context precision.
Usefulness combines relevant-evidence F1 with recommended missing-context
coverage. These are structural proxies, not human-operator ratings or evidence
of live-model quality. The independent policy determines the status and action
before the LLM runs. Neither LLM output nor operator decisions can control HVAC
equipment.

If an assessment triggers an eligible comfort escalation, the command-line
programs immediately emit an `urgent_policy_alert` JSON event on standard
error before invoking the LLM.
Programmatic callers can supply `on_urgent_alert` to `run` or `run_demo` for
the same early notification. A failed LLM still returns the policy alert and an
explicit failure status. This callback and standard-error event are not a
durable alarm service; real deployment requires independently monitored
delivery. Neither bundled dataset has a comfort-policy-eligible sensor, so
their default replays do not generate a comfort escalation.

## Evaluation and limitations

The scenario evaluator uses seven observed periods across both sources:
low-residual and largest-residual BDG2 and UCI holdout records, the warmest UCI
holdout sensor reading, and a three-hour-stale replay for each source. It does
not inject incidents or claim the selected periods are representative. Eligible
cases run through the LLM workflow; stale cases are blocked before model use.
Generated JSON reports are not included; use the commands above to create
current real-data outputs. The offline tests exercise the current agent with
mocked API responses, not a live provider. No field performance or deployment
readiness is shown.

The [paper PDF](module_summary.pdf) and its [source](module_summary.md) describe
the current LLM-led design and distinguish historical policy-only scenario
results from offline mock-based testing of the revised workflow.

The example comfort threshold is illustrative, not site-approved; it is not
applied to either public dataset. Residual anomalies are not diagnoses. This
prototype has no live building integration, real-time approved data pipeline,
authentication, durable audit storage, dashboard, or HVAC actuator. Qualified
operators retain responsibility for any action.

## Collected real-world datasets

The demo trains and evaluates separate hourly forecasters for the curated BDG2
office electricity/weather extract and the UCI residential appliance-energy
archive. BDG2 contributes 17,544 hourly records for one office meter and
matching weather. UCI contains 19,735 ten-minute source records; the loader
retains 3,289 complete hours, summing six Wh readings, converting to kWh, and
labeling each hour at its end. Neither dataset validates the comfort policy:
BDG2 lacks indoor temperature, while UCI's `T1` is a kitchen sensor and its
appliance-energy target is not HVAC or whole-building consumption. These are
historical exploratory replays, and gap interpolation before chronological
splitting may leak future values.
See the [dataset README](data/real_world/README.md) for licenses, checksums,
source mappings, and limitations.
