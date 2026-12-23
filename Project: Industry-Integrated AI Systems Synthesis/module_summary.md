# Building Energy and HVAC Operations Assistant

**Industry-Integrated AI Systems Synthesis**  
**Hsin-Wen Chang**

## Overview and Industry Context

Commercial buildings must maintain comfort while managing energy use and operating costs. HVAC demand varies with weather, schedules, occupancy, and equipment behavior. Operators must decide which readings merit investigation. Data-driven forecasting can support energy planning, but performance depends on available inputs and building context (Amasyali & El-Gohary, 2018).

This capstone designs a Building Energy and HVAC Operations Assistant: a read-only workflow that summarizes telemetry, forecasts near-term energy use, flags deviations, and prepares evidence for staff. It helps prioritize review; it does not diagnose equipment failure, promise savings, or autonomously change a thermostat. False alarms waste staff time, while missed comfort or equipment problems can affect occupants.

The prototype combines data validation, statistical context, chronological forecasting, deterministic policy gates, and an LLM-led evidence review. It now replays source-attributed public data from the Building Data Genome Project 2 (BDG2) and UCI Appliances Energy Prediction. The separate datasets are not treated as equivalent building signals: UCI appliance energy is residential, and its kitchen sensor is not used by the comfort policy. These exploratory replays do not establish deployment readiness.

## Integration Rationale

The system integrates methods informed by three earlier capstone projects. The statistical-analysis project contributed data inspection and descriptive reasoning. These become schema and range checks, short-gap handling, hourly profiles, and descriptive weather associations—not causal evidence. Neither public dataset contains measured occupancy; the synthetic schedule is confined to tests. The Bank Marketing dataset and findings are not reused.

The applied machine-learning project contributed model preparation and evaluation practices: compare against a baseline, hold out data, and interpret performance rather than treating training success as proof. Its Wine Quality data and model are not reused. The new system trains separate Random Forest regressors on hourly BDG2 electricity and UCI appliance-energy series. Because energy observations are ordered, it uses chronological training, calibration, and test partitions instead of shuffling adjacent hours (Roberts et al., 2017).

The agentic-workflow project contributed LLM tool invocation, temporary state, and human review; its Crossref task and tool are not reused. Here, a language-model agent reads three bounded evidence sources, selects source-backed facts, and identifies unavailable context after an independent policy sets the review status. Orchestration is central to eligible reviews without giving the model authority over building controls.

The components are complementary: statistical checks assess input quality, the model estimates demand, calibration contextualizes the latest residual, and deterministic rules block or escalate evidence. The agent retrieves context and selects a validated focus but cannot override policy or take physical action. This separates prediction, data quality, orchestration, and accountability.

## System Design and Technical Decisions

The default workflow loads an office electricity meter and matching site weather from the curated BDG2 extract, plus the complete UCI archive of residential appliance energy and indoor-environment measurements (Miller et al., 2020; Candanedo, 2017). `public_datasets.py` converts each source to its own hourly series; it sums six UCI ten-minute Wh readings, converts them to kWh, and labels each complete interval at hour end. Synthetic generation remains only for isolated unit and policy tests. The runnable demo and scenario evaluator use the collected measured records, not injected incidents.

Official downloads are the [BDG2 electricity CSV](https://media.githubusercontent.com/media/buds-lab/building-data-genome-project-2/9b97ccbe90096aff42ed4fd6493bf7ae692d7118/data/meters/raw/electricity.csv), [matching weather](https://media.githubusercontent.com/media/buds-lab/building-data-genome-project-2/9b97ccbe90096aff42ed4fd6493bf7ae692d7118/data/weather/weather.csv), [building metadata](https://media.githubusercontent.com/media/buds-lab/building-data-genome-project-2/9b97ccbe90096aff42ed4fd6493bf7ae692d7118/data/metadata/metadata.csv), and [UCI ZIP](https://archive.ics.uci.edu/static/public/374/appliances+energy+prediction.zip). Missing local files are downloaded and checksum-verified automatically. Either command supports `--policy-only` to run without API credentials; LLM synthesis is reported as skipped.

The quality stage checks columns, timestamps, duplicates, numeric conversion, and plausible ranges. It interpolates up to two consecutive missing samples inside a gap. Assessment is blocked when the latest required energy or weather readings are unusable, or when history needed for prediction is missing; older unresolved values may remain. Descriptive summaries report energy distribution, hourly averages, and correlation with outdoor temperature. Occupancy correlation is computed only when occupancy values are available; neither public dataset provides them. These are context, not causal evidence.

Each forecaster uses prior energy readings, current outdoor temperature, and next-hour calendar features, without fabricating occupancy. A Random Forest is trained chronologically: 70% for fitting, 15% for residual calibration, and 15% for testing. Mean absolute error (MAE) and root mean squared error (RMSE) are reported with persistence-baseline MAE. Separate historical series still cannot establish cross-site or future-season performance.

**Preprocessing limitation.** The chronological scores have an additional caveat: `validate_and_repair` interpolates gaps across the full series before the supervised rows are split. Interpolation can use a later reading to fill an earlier missing value, potentially leaking future information across a split boundary. The public-data replays use source observations and their existing gaps; these scenarios do not quantify the effect of interpolation. A stronger backtest would split by time first and impute each partition using only information available at that time, then recompute holdout metrics. Separately, descriptive statistics use the full series and can expose held-out context to the LLM, although they are not inputs to the reported forecast metrics.

Figure 1 shows the system flow, including the policy gate’s separate blocked and eligible paths.

[[FIGURE_ARCHITECTURE]]

For the latest reading, the prototype compares observed energy with a one-step forecast and thresholds absolute residuals at the 99th calibration percentile. This is not a probability of equipment failure. Anomaly detection depends on assumptions about normal behavior (Chandola et al., 2009). A separate gate blocks stale or unusable latest energy/weather data. The example 27.5°C comfort threshold is not applied to either public dataset: BDG2 lacks an indoor sensor, and UCI's T1 kitchen reading is context only, not a validated comfort-safety signal.

For eligible assessments, `BuildingOperationsAgent` uses a smolagents tool-calling LLM to read the assessment, descriptive statistics, and forecast metrics. It returns a structured signal relation, four to ten evidence IDs, and one to four IDs for unavailable context. Code checks the relation against the independent comfort and energy flags and resolves every selected fact to its source, value, and unit. A fixed explanation compares indoor temperature with its threshold and observed energy with expected energy, residual, and calibrated limit. When only one signal triggers, the packet labels the readings discordant while noting that the indicators measure different conditions. It also reports missing equipment status, maintenance history, measured occupancy, or operator observations. The LLM selects evidence; deterministic code renders the explanation and leaves policy status and action unchanged.

Each packet is compared with a deterministic reference summary. The accuracy proxy averages signal-relation agreement, source integrity, and missing-context precision. The usefulness proxy combines relevant-evidence F1 with recall of recommended missing context. A relation mismatch is reported and scored while the deterministic result remains authoritative. These transparent structural measures score packet contents, not natural-language quality, live-model reasoning, or actual operator usefulness. Mocked responses cannot establish live model performance.

Independent policy sets status and action before the LLM. Blocked cases never reach the model. Urgent escalation triggers a callback before invocation; the CLI writes it to standard error. Invalid evidence-ID type, count, or duplicates receive one correction attempt with feedback and re-reading; this may add cost. Unsupported IDs, other validation errors, a failed retry, or provider failure leave synthesis failed and policy unchanged; the CLI exits nonzero. The callback is not a durable alarm service; audit is in memory, and no actuator exists.

## Ethical Considerations and Responsible AI

The main ethical risks are operational harm, uneven performance, privacy, and misplaced confidence. False negatives can delay investigation; false positives can overload staff and erode trust. Precise-looking scores or summaries may be mistaken for diagnosis. The current demo identifies its public dataset and source files, exposes the observed value, forecast, residual, and limit, and directs staff to verify conditions. Eligible LLM reviews can send readings and derived context from these public datasets to the external provider; no private facility or occupant data are bundled. Neither dataset validates the safety policy. The NIST AI Risk Management Framework emphasizes lifecycle risk management and trustworthy system characteristics; these principles motivate separating evidence from policy and human decisions (Tabassi, 2023).

Bias can enter through missing sensors, inconsistent maintenance, and different schedules. A model trained on one site or season could underperform for another climate or operating pattern. The public datasets have no measured occupancy; the synthetic schedule remains only in unit tests. Actual use may differ, and occupancy data can reveal sensitive behavior. Real deployments should minimize or aggregate occupancy information, restrict access, set retention limits, and test across building types and periods.

Comfort limits are not universal. The 27.5°C value is an example review threshold, not a medical, legal, or engineering standard. Site operators and relevant requirements must define actual thresholds. A 99th-percentile residual cutoff also does not guarantee a one-percent deployment false-alarm rate; distribution shift, sensor drift, or calibration errors can change it. Blocking stale or unresolved data reduces confident conclusions from incomplete inputs, but can reduce availability.

The model service receives source-attributed public evidence over an external API. Any future private building information would require authorization, data minimization, contractual and security review, retention controls, and assessment of sensitive occupancy information. Model output may be incorrect, influenced by malicious content, or unavailable. Read-only tools, validated categories, fixed explanations, and an independent policy limit authority but do not establish sound reasoning. Facility operators and building owners remain accountable. A real system would also need access controls, durable audit retention, change management, incident procedures, and monitoring. This prototype is not a complete governance program.

## Evaluation and Reflection

Generated JSON reports are not included; running the demo or evaluator prints current results from bundled data, and `--output` writes a report file on request. The evaluator uses seven observed holdout periods: the lowest- and highest-residual cases from each dataset, the warmest UCI T1 reading, and a three-hour-stale replay for each source. It injects no synthetic incident. The ranking rules make the scenarios useful for exercising the workflow, not a representative accuracy or alert-rate estimate.

The revised LLM-led workflow was tested offline using mocked provider responses with the real agent and tool machinery. Tests verify both data loaders, source-linked evidence, missing or policy-ineligible comfort signals, deterministic-reference scores, unsupported or incomplete answers, unchanged policy actions, blocked stale replays, and continued scenario processing after provider failure. These tests establish integration and guardrails, not live LLM reasoning, latency, provider reliability, or field performance. No live-provider call or operational building evaluation is claimed.

The system meets its narrow demonstration goal: public time-series observations flow through forecasting and bounded LLM evidence orchestration while an independent policy retains decision authority. Its strength is separation of concerns and explicit source limitations. Its limitations include one commercial meter and one residential appliance dataset, missing occupancy and equipment context, a nonvalidated temperature sensor, a limited calibration period, and preprocessing before chronological splitting. A fixed residual quantile may fail under seasonal or building-level shifts; measured historical replay cannot establish future or commercial HVAC performance.

There is a safety–availability tradeoff. Blocking when the latest required readings are unusable avoids acting on poor current evidence, while unresolved historical gaps reduce the training data available. Short-gap interpolation is an estimate, not proof of correct sensor behavior. Interpolation before splitting also risks future-information leakage, so the chronological metrics should be treated as preliminary. The LLM adds cost, latency, external dependence, and nondeterministic failure; selected evidence and missing-context scores provide a repeatable comparison but cannot establish whether a live model improves operator decisions.

The evaluation supports a prototype conclusion, not an operational claim. Before deployment, use authorized building data, define site-specific policies, test seasonal and cross-building generalization, measure false alerts and missed incidents, evaluate live model failures and staff workload, and run in shadow mode. No control integration should proceed without safety, security, privacy, and operations review.

## Professional Relevance

This project demonstrates applied AI skills: translating an industry need into bounded requirements; validating and mapping authentic public time-series data; combining statistical context and predictive modeling; comparing against a baseline; and orchestrating LLM evidence tools under independent safeguards. It also demonstrates debugging, regression testing, and distinguishing mocked results and historical dataset replays from field evidence.

The design requires collaboration with facility operators, data owners, and privacy and security reviewers. An AI practitioner must make assumptions visible, preserve human accountability, and communicate when a system should not be used. The prototype is not production-ready, but its reproducible pipeline, scenario tests, and explicit non-actuation boundary provide a starting point for supervised validation.

## References

Amasyali, K., & El-Gohary, N. M. (2018). A review of data-driven building energy consumption prediction studies. *Renewable and Sustainable Energy Reviews, 81*, 1192–1205. https://doi.org/10.1016/j.rser.2017.04.095

Candanedo, L. (2017). *Appliances Energy Prediction* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5VC8G

Chandola, V., Banerjee, A., & Kumar, V. (2009). Anomaly detection. *ACM Computing Surveys, 41*(3), 1–58. https://doi.org/10.1145/1541880.1541882

Miller, C., Kathirgamanathan, A., Picchetti, B., et al. (2020). The Building Data Genome Project 2, energy meter data from the ASHRAE Great Energy Predictor III competition. *Scientific Data, 7*, 368. https://doi.org/10.1038/s41597-020-00712-x

Roberts, D. R., Bahn, V., Ciuti, S., Boyce, M. S., Elith, J., Guillera-Arroita, G., Hauenstein, S., Lahoz-Monfort, J. J., Schröder, B., Thuiller, W., Warton, D. I., Wintle, B. A., Hartig, F., & Dormann, C. F. (2017). Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. *Ecography, 40*(8), 913–929. https://doi.org/10.1111/ecog.02881

Tabassi, E. (2023). *Artificial intelligence risk management framework (AI RMF 1.0)* (NIST AI 100-1). National Institute of Standards and Technology. https://doi.org/10.6028/NIST.AI.100-1
