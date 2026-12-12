# Supplementary Demand-Forecasting Benchmark Metadata

This directory archives the benchmark metadata referenced in the paper's Supplementary Material (Supplementary Table S1 and Supplementary Figure S8). No proprietary or donor-level IPST data are included.

| File | Description | Paper Reference |
| --- | --- | --- |
| `demand_family_results.csv` | Setting counts, searched options, 2010--2023 donation-equivalent MAPE (%), and counts of group--months with >20% error (out of 1,280) for all 30 model families and the selected combination. | Supplementary Table S1, Supplementary Figure S8 |
| `demand_model_inputs.csv` | Summary of target routes, input feature groups, pooling structure, history/context grids, and native fitting objectives across all demand-forecasting implementations. | Supplementary Table S1 |
| `features.json` | Exact input feature column lists for the pretrained TabPFN time-series models (official features, calendar covariates, 360-column direct calendar/history feature set, and 241-column regional component feature set), together with causal future-perturbation check records. | Supplementary Table S1, Supplementary Section A.4 |
