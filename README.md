<!-- PAI-SG-LINKS:BEGIN -->
## Project Links

- [Project Portal](https://statera-library.github.io/#repo-01_vol_16_framework_based_workflows)
- [Statera Library Portal](https://statera-library.github.io/)
<!-- PAI-SG-LINKS:END -->

# Volume 16 — Framework-Based Workflows

> **Repository Status: Manuscript Upload in Progress**  
> The manuscript and technical materials for this repository are currently being prepared and uploaded. Please check back for updates.

## About This Volume

**Framework-Based Workflows** explains how to turn deep learning frameworks into dependable engineering pipelines. Knowing an API is not the same as delivering a model: a useful system also needs sound data handling, controlled training, traceable experiments, credible evaluation, and a maintainable path to deployment. This volume uses TensorFlow and Keras, PyTorch, and JAX with Flax to show how those stages fit together.

The chapters begin with shared foundations and framework-specific pipelines, then move to practices that apply across frameworks: data preparation, training, tracking, reproducibility, acceleration, evaluation, and inference. Project templates, migration guidance, industrial examples, and checklists complete the sequence. Many sections include code so that readers can connect each concept to an implementation.

**Chapter 01 — Framework Workflow Foundations.** This chapter explains why structured workflows matter and follows a project from data through training, evaluation, and deployment. It compares eager, graph, and JIT execution, introduces automatic differentiation and computation graphs, examines CPU, GPU, and TPU execution, and sets out criteria for choosing a framework.

**Chapter 02 — TensorFlow and Keras Pipelines.** Readers verify an installation, build Keras models, and feed them with tf.data input pipelines. Image and text classification examples lead into custom training loops, callbacks, checkpoints, and TensorBoard, followed by SavedModel export and the basics of TensorFlow Serving.

**Chapter 03 — PyTorch Training Pipelines.** This chapter builds a PyTorch pipeline from its components: tensors and autograd, Dataset and DataLoader, and models defined with nn.Module. It writes training, validation, and test loops from scratch, saves best and last checkpoints, applies mixed precision and TorchMetrics, and covers TorchScript, torch.compile, and export.

**Chapter 04 — JAX and Flax Training Pipelines.** JAX asks engineers to think in pure functions and explicit state. This chapter introduces JAX arrays and the jit, grad, vmap, and pmap transformations, then combines Flax models with Optax optimizers and checkpointed training state. Image classification, Transformer, and multi-device examples show the functional style in practice.

**Chapter 05 — Data Pipeline Workflows.** Model quality is bounded by the data that reaches the training loop. This chapter covers design principles and dataset organization for images, tables, and text, together with augmentation, caching, prefetching, and parallel loading. It gives separate attention to preventing data leakage and to validating schemas before training begins.

**Chapter 06 — Model Training Workflows.** This chapter treats training as a sequence of deliberate decisions: loss functions, optimizers and schedulers, batch size, learning rate, and epoch strategy. It then addresses regularization, early stopping, checkpointing, and hyperparameter search, and closes with a debugging checklist for runs that fail or stall.

**Chapter 07 — Experiment Tracking.** Results that cannot be traced cannot be compared. This chapter establishes naming and folder rules, records runs in CSV, JSON, and YAML logs, and applies TensorBoard, MLflow, and Weights and Biases. It also introduces the model registry concept and structured experiment comparison tables.

**Chapter 08 — Reproducibility.** Repeating a result requires control over more than the source code. This chapter covers random seeds, deterministic training settings, and environments locked with Conda, pip, and Docker. Data versioning, Git practice, configuration-driven training, and generated reports connect each result to the conditions that produced it.

**Chapter 09 — Distributed and Accelerated Workflows.** This chapter clarifies when to move from one GPU to multiple GPUs or nodes. It works through TensorFlow distribution strategies, PyTorch Distributed Data Parallel, and JAX pmap and sharding, then uses mixed precision, gradient accumulation, and GPU profiling to locate and relieve performance bottlenecks.

**Chapter 10 — Evaluation and Model Selection Workflows.** Evaluation is presented as a pipeline rather than a final score. The chapter develops workflows for classification, object detection, and NLP, adds cross-validation and systematic error analysis, and shows how to compare candidate models and justify the one selected.

**Chapter 11 — Inference and Deployment Workflows.** This chapter manages the transition from training code to a dependable inference path. It covers model export from TensorFlow, PyTorch, and JAX, ONNX conversion, batch pipelines, and real-time APIs. Edge AI inference, quantization, and optimization address devices with limited memory, compute, and latency budgets.

**Chapter 12 — End-to-End Project Templates.** Reusable templates turn the preceding methods into working project structures. Starting from a standard layout, the chapter provides templates for image classification, object detection, tabular machine learning, NLP classification, time series, and LLM fine-tuning, so that new work begins from a consistent and reviewable baseline.

**Chapter 13 — Framework Comparison and Migration.** TensorFlow, PyTorch, and JAX are compared by modeling style, data pipelines, training loops, and deployment options. The chapter then outlines migration strategies from TensorFlow to PyTorch and from PyTorch to JAX, helping teams weigh the engineering cost of a change against its expected benefit.

**Chapter 14 — Industrial Workflows and Case Studies.** This chapter places framework workflows under industrial constraints. Its examples span manufacturing vision, robotics perception, medical imaging, retail AI, and edge inspection, and a production MLOps case study connects development practice with the demands of operating a deployed system.

**Chapter 15 — Checklists and Best Practices.** The final chapter condenses the volume into checklists for project start, data pipelines, training, debugging, experiment tracking, reproducibility, and deployment. Teams can use them as review gates that expose missing evidence before a project advances to its next stage.

Across these topics, the central principle is that **a workflow is an engineering asset**. Frameworks and hardware change, but clear data contracts, versioned configurations, recorded experiments, and explicit release criteria remain valuable. They let teams reproduce results, diagnose failures, and replace individual components without rebuilding the entire system.

For **Physical AI**, these practices link model development to machines operating in the real world. Perception models must be trained on traceable data, evaluated under relevant conditions, and optimized for on-device latency and power limits. The **Physical AI Spider Grid (PAI-SG)** provides an architectural context for distributing this work across edge devices, on-premise systems, and cloud infrastructure while keeping safety responsibilities explicit.

---

## Chapter Directory

- [Chapter 01 — Framework Workflow Foundations](Chapter_01_Framework_Workflow_Foundations/)
- [Chapter 02 — TensorFlow and Keras Pipelines](Chapter_02_TensorFlow_Keras_Pipelines/)
- [Chapter 03 — PyTorch Training Pipelines](Chapter_03_PyTorch_Training_Pipelines/)
- [Chapter 04 — JAX and Flax Training Pipelines](Chapter_04_JAX_Flax_Training_Pipelines/)
- [Chapter 05 — Data Pipeline Workflows](Chapter_05_Data_Pipeline_Workflows/)
- [Chapter 06 — Model Training Workflows](Chapter_06_Model_Training_Workflows/)
- [Chapter 07 — Experiment Tracking](Chapter_07_Experiment_Tracking/)
- [Chapter 08 — Reproducibility](Chapter_08_Reproducibility/)
- [Chapter 09 — Distributed and Accelerated Workflows](Chapter_09_Distributed_and_Accelerated_Workflows/)
- [Chapter 10 — Evaluation and Model Selection Workflows](Chapter_10_Evaluation_and_Model_Selection_Workflows/)
- [Chapter 11 — Inference and Deployment Workflows](Chapter_11_Inference_and_Deployment_Workflows/)
- [Chapter 12 — End-to-End Project Templates](Chapter_12_End_to_End_Project_Templates/)
- [Chapter 13 — Framework Comparison and Migration](Chapter_13_Framework_Comparison_and_Migration/)
- [Chapter 14 — Industrial Workflows and Case Studies](Chapter_14_Industrial_Workflows_and_Case_Studies/)
- [Chapter 15 — Checklists and Best Practices](Chapter_15_Checklists_and_Best_Practices/)

---

# Statera Working Group — Physical AI Knowledge Initiative

## About This Working Group

The **Statera Working Group** is an open technical knowledge initiative supporting research, engineering education, and responsible collaboration across artificial intelligence, robotics, autonomous systems, and Physical AI. Its repositories organize manuscripts, conceptual architectures, and technical studies to make foundational ideas accessible and encourage reproducible discussion. Educational examples and proposed architectures should not be understood as certified products or validated deployments unless the necessary supporting evidence is provided.

---

## Physical AI Spider Grid (PAI-SG)

![Physical AI Spider Grid](assets/Spider_Grid.png)

The **Physical AI Spider Grid (PAI-SG)** describes a conceptual framework linking robot-local **Edge AI**, facility-level **On-Premise AI**, and distributed **Cloud AI** capabilities. Learning and evaluation workflows may span these layers, while immediate control, safety supervision, data governance, and operational responsibilities must remain clearly assigned. The framework is intended to support an integrated view of sensing, representations, learning, planning, deployment, and continuous improvement.

---

## Global Collaboration

Researchers, practitioners, universities, and industrial teams are welcome to contribute technical corrections, reproducible experiments, educational material, and thoughtful comparisons of learning methods. Contributions should respect data provenance, intellectual property, applicable licenses, privacy, and safety requirements. Public repositories should contain only material approved for release.

---

## Research, Contribution, and Donation

This repository supports open technical discussion and responsible knowledge sharing. Collaboration and voluntary support do not imply endorsement, certification, or verification of any reported result. Performance claims should include their evaluation protocol, data conditions, compute budget, and known limitations.

---

## Contact

**Richard Minsoo Go**  
Statera Working Group

**Research Contact:** [gominsoo888@gmail.com](mailto:gominsoo888@gmail.com)

---

**Physical AI Spider Grid (PAI-SG)**  
*Connecting Physical Intelligence — From Edge to Collective Intelligence — For a Smarter Real World*

**Many Robots · One Intelligence · A Smarter Tomorrow**
