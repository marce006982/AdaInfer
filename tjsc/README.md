# AdaInfer: Deadline-Aware Model Selection with Routine-Time Reservation for Edge Inference

TJSC manuscript companion artifact (version v2.1.1-tjsc). Authors: Yu Gong and Ling Wang, Harbin Institute of Technology.

This version is a distinct deadline-aware FIFO model-selection mechanism, not the tabular Q-learning controller in the legacy v1.0.0 artifact.

## Contents

- records/Orin_Verified/, records/Thor_Verified/, records/RTX5060Ti/: measured calibration, frozen request cohorts, arrival plans, matched request-level inference outcomes and summaries; Orin also includes the closed-loop experiment.
- records/scan_summary.json: all 84 development load-deadline cells, with all policies and group-disjoint folds.
- records/TJSC_Confirmatory/ablation_grid.json: all component and service-quantile ablations.
- records/manuscript_audit.json, review_v2_evidence.json and table_fragments.json: manuscript aggregates and paired comparisons.
- replay/: controller, replay, online and closed-loop experiment scripts; alfworld_budget_pilot_20261201/: measured pilot data and inference client.
- verify.py: integrity, request-level and aggregate audit; SHA256SUMS.txt: release manifest.

## Verify the reported results

Python 3.10 or later; the offline checks use only the standard library and do not require an accelerator or network.

    git clone https://github.com/marce006982/AdaInfer.git
    cd AdaInfer
    git checkout v2.1.1-tjsc
    python -B tjsc/verify.py

The initial matched online campaigns contain 272 runs and 13,056 request positions on Jetson Orin, Jetson Thor and RTX 5060 Ti, including the second model pair and normalized desktop load. The closed-loop records contain 384 episode instances. Repeated task states across arrival seeds are not independent observations. The 84-cell development grid is a replay of measured service time and correctness, not 84 new live campaigns.

## Rerun development replay

Use a disposable copy of tjsc/ because the original research scripts write result files next to themselves.

    cd tjsc/replay/ccf_b_20261201
    python scan.py
    cd ../TJSC_Confirmatory
    python tune_and_ablate.py

The controller is implemented in replay/ccf_b_20261201/opportunity.py (select("reserve", ...)). The two-budget condition is evaluated at dispatch, with calibration-only admission of a candidate model when its recovery correctness exceeds that of the compact model. The standalone utility replay/ccf_b_20261201/quality_admission.py evaluates the deployment eligibility from calibration JSONL. Model admission can fall back to all-small; the manuscript's fallback counts are measured in the existing independent all-small runs, not a fresh gated GPU campaign.

## Live inference

The original client expects OpenAI-compatible local llama.cpp servers at 127.0.0.1:18161 and 127.0.0.1:18162, using Qwen3-0.6B and Qwen3-4B GGUF Q4_K_M (or the explicitly identified Phi-4 alternative). Match the models, quantization, token cap, deadlines and arrival plans in the records. replay/ccf_b_20261201/live.py and replay/stability_independent_20261201/independent_online.py contain the original execution path. The device-specific deployment/server startup and native ALFWorld game files are not bundled; for native closed-loop reruns obtain ALFWorld/TextWorld/Fast Downward and the official games separately, reconstruct the game mapping from the frozen case manifests and adapt the local environment. The offline verification above reproduces the reported statistics without this setup.

## Data and licensing

The included measurements, response records and derived states are the research artifacts; model weights, third-party game binaries, service logs, device configuration dumps and unrelated experiments are not included. The project's existing code license (MIT) and original data license (CC BY 4.0) are retained. ALFWorld/TextWorld-derived content remains subject to applicable upstream licenses; see third_party/ for notices.

ALFWorld: https://github.com/alfworld/alfworld (Shridhar et al., ICLR 2021). TextWorld: https://github.com/microsoft/TextWorld (Cote et al., 2018). Model weights must be obtained under their respective model licenses.

The legacy Q-learning artifact remains available in the v1.0.0 release.

## Independent-cohort and workload sensitivity evidence

Version v2.1.1-tjsc includes the complete 56-run Orin evaluation on 24 task groups disjoint from both the calibration and first evaluation cohorts (2,688 request positions). In total the next-action campaigns contain 328 runs and 15,744 request positions. The independent cohort includes all seven tested policies, including the calibration-tuned static slack comparator. All outcomes are retained, including negative comparisons. The unchanged reserve obtains 256/384 timely-correct responses, versus 289/384 for head slack and 271/384 for tuned static, with 89 versus 179 and 123 larger-model calls respectively.

The additional records include the frozen cohort and protocol, per-request outputs and plans, eight arrival-rate-change replay conditions and twenty request-composition replay conditions. Use:

    python -B tjsc/verify.py
    python -B tjsc/verify_review.py

The second command independently reconstructs all 2,688 fresh-cohort decisions, parses raw model outputs, checks deadlines and queue visibility, and reproduces the 20-cell composition replay from the original measured development outcomes. The eight dynamic-arrival replay results can be regenerated using replay/TJSC_Confirmatory/drift_replay.py in a disposable copy. The native live execution script is replay/TJSC_Confirmatory/confirmatory_live.py; copy the frozen independent_cases.json, independent_manifest.json, tuned_static.json and independent_inventory.json from records/TJSC_Confirmatory/ and configure local models/environment. The archived records permit offline verification without device setup. No new GPU outcomes were collected for the composition replay.

## Paired quality-resource accounting

Run python -B tjsc/verify_joint_resource.py to reconstruct the five Qwen-pair online comparisons against head slack from matched request IDs, arrival plans and deadlines. The table reports 1,728 request positions per policy; the Orin pool has 768 positions per policy. These are descriptive totals, not independent observations or estimates for a deployment mixture. Cumulative service time is measured worker service, not energy. All underlying records are unchanged from v2.1.0-tjsc.
