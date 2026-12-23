# LLM-Orchestrated Building Energy and HVAC Operations Assistant

## Purpose and industry context

Commercial-building operators must investigate unusual energy use while
protecting occupant comfort. This prototype combines energy forecasting,
statistical context, and an LLM agent into a **read-only review workflow**.
The agent orchestrates evidence retrieval for each eligible assessment; the
system does not diagnose equipment, operate HVAC controls, or guarantee savings.
The default demo and scenario evaluator replay collected public data from BDG2
and UCI. The prototype is not approved for operational use: historical research
data do not constitute an approved live building feed.

## Integration and rationale

This is new synthesis work combining methods from three earlier projects:

1. **Statistical Analysis Using Python:** schema, range, gap, and descriptive
   analysis techniques are adapted to building-like time series. Correlations
   provide context, not causal explanations.
2. **Applied Machine Learning:** model evaluation and baseline comparison are
   adapted to a chronological forecast and calibrated residual threshold.
   The earlier wine data and model are not reused.
3. **Autonomous and Semi-Autonomous Agentic Workflows:** the LLM tool-calling
   pattern is adapted to select building evidence and produce a bounded,
   source-grounded evidence packet, with explicit human oversight. The earlier
   research tool is not reused.

These components form a pipeline rather than separate demonstrations:
validated readings feed statistics and forecasting, a deterministic policy
screens the resulting assessment, and an LLM selects evidence context for an
eligible review. Code validates each selected source and scores evidence
relevance against a deterministic reference; these scores are structural
proxies, not human judgments. The LLM is attempted for every eligible review,
but it does not determine policy status or physical actions.

## Architecture and data flow

```mermaid
flowchart TD
    BDG2["BDG2 office meter + matching site weather"]
    UCI["UCI residence: 10-minute appliance + environment readings"]
    DATA["Normalize source-specific hourly series"]
    QA["Validate timestamps, ranges, and gaps"]
    STATS["Descriptive operating statistics"]
    ML["Random Forest forecast + persistence baseline"]
    CAL["Calibration residual threshold"]
    ASSESS["Latest forecast, residual, comfort and quality assessment"]
    POLICY["Deterministic safety policy"]
    BLOCK["Blocked review: restore or verify sensor data"]
    AGENT["BuildingOperationsAgent: LLM tool orchestration"]
    TOOLS["Read-only tools: assessment, statistics, forecast metrics"]
    CHECK["Validate signal relation, sourced IDs and context gaps"]
    RETRY["One correction retry: re-read all sources"]
    OUTPUT["Policy status + action + evidence packet + proxy scores"]
    ALERT["Optional urgent callback / CLI stderr event"]
    FAIL["Failed synthesis + unchanged policy result"]
    HUMAN["Human review and in-memory audit"]

    BDG2 --> DATA
    UCI --> DATA
    DATA --> QA
    QA --> STATS
    QA --> ML
    ML --> CAL
    QA --> ASSESS
    ML --> ASSESS
    CAL --> ASSESS
    ASSESS --> POLICY
    POLICY -->|escalation; callback supplied| ALERT
    POLICY -->|stale or unresolved| BLOCK
    POLICY -->|eligible| AGENT
    STATS --> TOOLS
    ML --> TOOLS
    ASSESS --> TOOLS
    AGENT --> TOOLS
    TOOLS --> AGENT
    AGENT --> CHECK
    AGENT -->|handled LLM failure| FAIL
    CHECK -->|invalid ID shape, count or duplicates; first attempt| RETRY
    RETRY --> AGENT
    CHECK -->|other invalid output or retry fails| FAIL
    POLICY --> OUTPUT
    CHECK --> OUTPUT
    OUTPUT --> HUMAN
```

## Executable workflow

1. `public_datasets.py` loads the selected BDG2 office meter and matching
   weather, and aggregates the UCI residence's six ten-minute appliance-energy
   and temperature observations into complete hourly records labeled at hour
   end. UCI Wh is summed and converted to kWh; its T1 kitchen temperature
   remains contextual and is not eligible for the comfort policy. BDG2 has no
   indoor temperature or measured occupancy. `generate_synthetic_building_data`
   remains only for isolated unit and policy tests. `validate_and_repair` checks timestamps,
   ranges, and required energy/weather readings, interpolates at most two
   interior hourly gaps, and reports unresolved values. Readiness is based on
   the newest required readings; older unresolved rows remain visible and are
   omitted from supervised samples where features or targets are unavailable.
2. `summarize_operating_patterns` calculates descriptive statistics for each
   repaired source. `fit_and_evaluate` trains a Random Forest on chronological
   supervised rows using approximately 70% training, 15% calibration, and 15%
   holdout. It reports holdout model MAE and RMSE and persistence MAE. The
   99th percentile of absolute calibration residuals is an illustrative anomaly
   threshold, not a failure probability. Interpolation and descriptive
   statistics are computed before this split, so evaluation is not fully
   leakage-free.
3. `latest_assessment` compares the latest observed energy with a one-step
   prediction, and makes a next-hour forecast. It blocks if the latest
   required energy/weather readings are unusable, if the data are older than
   two hours or dated in the future, or if there is missing
   history needed for the latest prediction. Unless an `as_of` time is supplied,
   it uses the final reading's timestamp as the reference time rather than
   the wall clock. The demo and scenario evaluator replay historical data at its
   observation time. The illustrative 27.5 C comfort threshold is evaluated
   only for a sensor explicitly marked eligible; neither public source currently
   qualifies.
4. `BuildingSafetyPolicy` sets a fixed status and operator action before the
   LLM runs, in this order: blocked data, comfort escalation, energy-anomaly
   review, or no alert. Comfort escalation takes precedence when both comfort
   and energy flags are present. Blocked assessments do not proceed to the LLM.
   An eligible comfort reading can be compared with the threshold before
   blocking, so the blocked assessment may contain a comfort-breach flag.
   Blocking takes precedence: escalation is suppressed and the action is to
   verify or restore sensor data.
5. For eligible cases, `BuildingOperationsAgent` runs a
   `smolagents.ToolCallingAgent` with three bounded read-only tools:
   `read_assessment`, `read_statistics`, and `read_forecast_metrics`. Each
   serializes its supplied dictionary as JSON; non-finite values cause
   serialization to fail. The model must read each tool exactly once per
   attempt. The agent is configured with five steps and one tool thread.
   Repeated reads in an attempt are rejected.
6. The LLM returns exactly three JSON fields: `alert_relation`, four to ten
   `evidence_ids`, and one to four `missing_context_ids`. The allowed relation
   is computed from the comfort and energy flags. Evidence IDs must resolve to
   facts from the assessment, statistics, or forecast metrics; missing-context
   IDs must come from the explicit unavailable-context list. An evidence-ID
   selection with the wrong type or count, non-string IDs, or duplicates
   receives one retry with validation feedback; the agent re-reads all three
   sources. Unsupported IDs, other validation errors, and a selection still
   invalid after that retry fail validation. A successful response records
   `selection_retry_count` as zero or one. A valid but incorrect
   relation is retained as an explicit warning and scored against the reference;
   the deterministic relation remains authoritative.
7. The packet renderer constructs a fixed explanation comparing observed and
   expected energy, residual magnitude and calibrated limit, and includes
   source attribution. It compares indoor temperature with a comfort threshold
   only when that sensor/policy combination is eligible; otherwise it explains
   why comfort is unavailable or unvalidated. It labels single-channel
   comfort/energy findings as discordant signals, not proof of bad data. Every
   selected fact includes an ID, value, unit, and source path. Known missing
   assessment values and model-selected unavailable context are listed
   separately.
8. Each packet is compared with a deterministic reference derived from the
   same policy flags and available evidence. Accuracy is the mean of relation
   agreement, citation integrity, and missing-context precision. Usefulness is
   `0.8 * relevant-evidence F1 + 0.2 * recommended-missing-context recall`.
   These transparent structural proxies do not evaluate prose quality, live
   model reasoning, or actual operator usefulness.
9. The result combines the policy's status and action with the validated
   synthesis and successful tool-call record. On escalation,
   `BuildingOperationsAgent.run` invokes `on_urgent_alert`, if supplied, with
   the policy status and action before creating or calling the model. Both CLIs
   supply a callback that writes a flushed JSON event to standard error.
   Programmatic callers receive no early notification unless they supply a
   callback. A human may record a constrained decision in memory; no tool can
   write a setpoint, dispatch equipment, or open a work order.

The wrapper handles `LLMConfigurationError`, `smolagents` `AgentError`, and
`SynthesisValidationError` by returning the unchanged policy result with
`llm_orchestration.status` set to `failed` and an error category. The command-line
programs output results and exit nonzero for these handled failures; the scenario
evaluator continues through its cases. Successful source/schema validation is
`completed`; a relation mismatch remains visible as a warning and score.
Ineligible data produce `blocked_before_model`. Unexpected exceptions,
including callback exceptions, can still interrupt the workflow and are not
represented by this failure status. A failed synthesis is not a successful
LLM review.

The LLM chooses which available evidence to prioritize and which unavailable
context to surface. The displayed explanation is generated from a fixed
template and source values rather than unverified model prose. The evaluation
is a deterministic comparison of selections, not a human evaluation. A packet
can fail validation; it cannot change the independent policy result. Tool use
and matching source paths do not prove that the selected facts are relevant or
that a live model reasoned correctly. This is bounded orchestration, not an
autonomous operations expert.

## Boundaries, risks, and tradeoffs

- Eligible runs use an OpenAI-compatible client configured for `gpt-4o-mini`
  at the external Vocareum endpoint, with a 30-second client timeout. The
  model receives source-attributed readings and derived statistics from the
  selected public dataset. No private occupant or facility data are bundled.
  Any future private building data require separate consent, contractual and
  security review, minimization, access controls, and retention policies before
  transmission.
- The policy result is computed before model invocation, and the exposed tools
  cannot modify it or actuate equipment. Output validation rejects extra
  response fields, unsupported relation categories, unknown IDs, and missing
  source reads. A valid but incorrect relation is warned and scored rather than
  used to replace the deterministic relation. These safeguards do **not**
  detect or prevent prompt injection, prove that evidence is useful to operators,
  or stop manipulated model output from causing synthesis failure. Source-linked
  facts are not proof of causal faults.
- Requiring an LLM introduces latency, cost, provider availability, and
  nondeterministic failure. A correction retry can add provider calls and cost;
  responses still failing validation leave the synthesis incomplete, although
  the independent policy result remains available. The early alert
  callback and stderr event are process-local, not a durable or monitored
  delivery channel; they do not prove that an operator received an alert.
  The scenario evaluator processes cases sequentially, so earlier model calls
  can delay a later scenario's alert. Production needs independent, reliable
  alert routing and monitoring.
- The test-only simulated schedule and example thresholds can misrepresent
  actual occupant needs. Uneven sensor quality or building-specific behavior
  may yield unequal performance. Site-approved policies and cross-building
  validation are needed.
- Human verification protects against unsafe automation but adds workload;
  false alerts can cause fatigue and missed alerts can delay intervention.
  The in-memory audit is not durable, authenticated, or production-ready.

## Collected real-world datasets

The source-attributed datasets are documented with licenses, checksums, and
limitations in [data/real_world/README.md](data/real_world/README.md). The demo
trains separate models using the 17,544-row BDG2 office electricity meter and
matching weather extract, and hourly aggregates from the complete UCI
residential appliance-energy archive. BDG2 source-file gaps remain unaltered;
bounded in-memory interpolation is reported. The UCI appliance target is not
HVAC or whole-building consumption. Neither source validates the comfort
policy: BDG2 has no indoor sensor, and UCI's T1 kitchen sensor is not approved
for that decision.

## Evaluation and reflection

No generated JSON reports are included. Run the demo or evaluator to create
current outputs from the bundled public datasets. The scenario evaluator uses
seven observed holdout periods across BDG2 and UCI: low- and high-residual
observations, UCI's warmest holdout T1 reading, and a three-hour-stale replay
per source. It injects no incidents; the selection rules define exploratory
examples, not a representative accuracy benchmark.

The revised system is exercised offline with mock provider responses and the
real agent/tool machinery. Tests check both public data adapters, source-linked packet construction,
discordant signals, unavailable context, deterministic-reference scores,
fabricated or incomplete evidence, unchanged policy action, blocked input
without a model request, early urgent alert delivery, provider failures, and
scenario routing. Mock responses demonstrate integration and guardrails, not
model reasoning quality, latency, live-provider reliability, or resistance to
prompt injection. The model and policy evaluation remains exploratory and
dataset-limited; no live provider or operational building run is claimed.
The earlier unresolved-reading crash is covered by a deterministic regression
test. Invalid model answers that are not corrected by the bounded retry, or
omitted evidence calls, report a failed synthesis while preserving the policy
decision.

The system meets its narrow demonstration goal of combining forecasting and
bounded LLM orchestration under independent human-review safeguards. It cannot
establish field accuracy, occupant outcomes, reliable provider behavior, or
operational readiness. Before deployment, evaluate authorized operational
data across more sites and seasons, measure false alerts and missed incidents,
test real model behavior and failures, assess staff workload and privacy, and
conduct a monitored shadow trial under site-specific governance.

## Reproducibility and historical artifacts

See the [README](README.md) for environment setup, credentials, commands, and
tests. The accompanying [paper](module_summary.pdf) and
[source](module_summary.md) describe the LLM-led design.
