# AdaInfer — IEEE Internet of Things Journal artifact

Companion code and measured experiment records for **AdaInfer: Mitigating Scheduling Traps of LLM Recovery Escalation on Shared Non-Preemptive Edge Accelerators** (Yu Gong and Ling Wang).

## Contents
- `code/orin/`, `code/thor/`: experiment implementation and scheduling scripts collected from the embedded platforms. Python and CUDA source files are preserved; launchers, model weights, and device logs are not included.
- `records/orin/e1/`, `records/thor/e1/`: prefill/decode phase measurements and controlled FIFO blocking experiments.
- `records/{orin,thor}/e2_calibrated/`: calibrated dynamic-context experiments.
- `records/orin/e2_3_length_live/`: online fixed-P90 versus length-aware-P90 experiments.
- `records/orin/homebench_quality_20261210/`: selected Qwen2.5 AIoT calibration, load-sweep and online mixed-workload and foreground-contention records. The older Qwen3 AIoT campaign is not included in this artifact.
- [Embodied-agent cross-platform serving experiments](../embodied/README.md): prior paired ALFWorld cohorts, replay baselines and verification scripts, including desktop reference measurements.

Records are exported from the original experiments, not synthetic reconstructions. The export omits third-party benchmark text, generated textual responses, raw telemetry, private configuration, and model weights; numeric timing, request identifiers, correctness labels, policy outcomes and aggregate results are retained where available. These are measurement records, not a redistribution of HomeBench or ALFWorld. Obtain upstream datasets independently and respect their terms. The embodied-agent measurements retain their existing verification workflow.

## Reproduction scope
The archived source is provided for inspection and adaptation. Native runs require the original compatible llama.cpp build, local GGUF models, regenerated benchmark inputs and platform-specific configuration. The code uses local experiment paths and imports earlier controller code under `../embodied/replay/`; configure those paths and arguments before attempting native runs. This release is not a claim of complete one-command reproduction. No GPU experiments were rerun for this export.

Use the existing offline verifiers for the embodied-agent serving experiments:
```bash
python -B embodied/verify.py
python -B embodied/verify_review.py
python -B embodied/verify_joint_resource.py
```
Verify the new files against `iotj/SHA256SUMS.txt` (paths relative to `iotj/`).

## Provenance
Collected on 2026-12-10 from the corresponding Orin and Thor experiment directories. No manuscript, review correspondence or unpublished unrelated research is distributed here.

To check the file hashes and principal online timely-correct counts, run python -B iotj/verify.py from the repository root.
