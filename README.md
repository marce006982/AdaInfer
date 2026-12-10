# AdaInfer: Mitigating Scheduling Traps of LLM Recovery Escalation on Shared Non-Preemptive Edge Accelerators

**Yu Gong and Ling Wang — Harbin Institute of Technology**

Code and experimental measurement records accompanying the IEEE Internet of Things Journal submission. AdaInfer is a two-stage, FIFO-preserving admission controller for recovery-triggered LLM model escalation on shared non-preemptive edge accelerators.

## Artifact layout

| Directory | Contents |
|---|---|
| [iotj/](iotj/README.md) | Prefill/decode measurements, FIFO blocking, dynamic context, P90 ablation, HomeBench-derived AIoT mixed traffic, and concurrent CUDA vision experiments on Jetson Orin and Thor |
| [embodied/](embodied/README.md) | Paired embodied-agent measurements, model admission and controller code, load/deadline replay, independent cohorts and supporting offline verification; desktop GPU reference data |

## Offline checks

Python 3.10+; no GPU or model download required for these checks.

```bash
python -B iotj/verify.py
python -B embodied/verify.py
python -B embodied/verify_review.py
python -B embodied/verify_joint_resource.py
```

These checks validate the included measurement records and selected reported aggregates. Native hardware runs require compatible local llama.cpp builds, model weights and upstream benchmark inputs; see the directory READMEs. The archive is not a claim of complete one-command native reproduction.

## Licensing

Original code: [MIT](LICENSE-CODE). Original measurement data: [CC BY 4.0](LICENSE-DATA). Third-party benchmark-derived material remains subject to upstream terms; see [notices](embodied/third_party/). Model weights are not distributed.

## Citation

See [CITATION.cff](CITATION.cff). Version: v3.1.0-iotj.
