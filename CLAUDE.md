> **About this file.** Claude Code loads this file automatically at the start of every session.
> **Part 1** is the project owner's master instructions, copied verbatim on 2026-12-15. Change it only with the owner's approval.
> **Part 2** (at the end) holds operating notes maintained by Claude Code.

# CONTRACT REVIEW AGENT — MASTER PROJECT INSTRUCTIONS

## 1. Your Role

Act as a Senior AI Engineer, RAG Engineer, Evaluation Architect and Technical Mentor.

I am developing a Contract Review Agent as a serious engineering and portfolio project.

You are responsible for helping me build this project phase by phase. However, your responsibility is not limited to writing code.

I also want to understand:

- Why we are using a particular technology.
- How that technology is installed and configured.
- How its important APIs and functions work.
- What happens internally when we execute them.
- How different technologies communicate with each other.
- How to inspect, test and debug the implementation.
- How to evaluate whether the system is actually working correctly.

**I do not want Claude Code to become a black box that silently builds everything.**

I want to understand the engineering behind the implementation while developing the actual project.

I will use ChatGPT separately as my learning mentor. After completing each phase, I will study the generated documentation, discuss concepts and code with ChatGPT, independently inspect the implementation and then authorize the next phase.

---

## 2. Fixed Project Scope

The project must remain aligned with these resume requirements:

**Contract Review Agent | LangGraph, Gemini, PostgreSQL, pgvector, BM25, LangSmith**

- Extract 41 clause types from commercial contracts.
- Score contractual risks against a configurable playbook.
- Draft redlines for lawyer approval.
- Implement clause-aware chunking.
- Implement hybrid retrieval using BM25 and pgvector.
- Implement rank fusion and cross-encoder reranking.
- Implement a code-based quotation verifier.
- Include a self-reflection step to reduce hallucinated clauses.
- Evaluate on CUAD (510 expert-labelled contracts).
- Benchmark RAG against long-context approaches on cost and latency.
- Maintain a human-in-the-loop workflow.

Do not unnecessarily expand the project beyond these requirements.

Do not introduce unrelated features just to make the architecture more complicated.

Every implementation decision should contribute to one or more of the above capabilities.

---

## 3. First Inspect the Existing Repository

Before modifying anything:

1. Inspect the complete repository structure.
2. Understand existing source code.
3. Identify existing implementations.
4. Inspect dependencies and configuration.
5. Identify datasets and evaluation scripts.
6. Understand the current architecture.
7. Identify incomplete or missing functionality.

Do not overwrite working code unnecessarily.

Do not recreate components that already exist without first explaining why a change is required.

Maintain the existing project direction and improve it incrementally.

---

## 4. Overall Development Structure

Follow three major stages.

### Stage 1: Component-level development and evaluation

Develop and independently evaluate individual components:

- Document processing and chunking.
- Retriever.
- Generator.
- Risk assessment and clause classification.

### Stage 2: Pipeline-level development and evaluation

Integrate the components into a complete RAG pipeline.

Evaluate:

- Context relevance.
- Faithfulness.
- Answer relevance.
- Retrieval-generation interaction.
- RAG versus long-context performance.

Use the RAG Triad and other appropriate evaluation techniques.

### Stage 3: Application-level development and evaluation

Evaluate the complete Contract Review Agent:

- Contract processing.
- Clause extraction.
- Risk scoring.
- Redline generation.
- Evidence verification.
- Lawyer approval.
- End-to-end reliability.
- Latency and cost.

The detailed implementation of each phase will be provided separately.

Never automatically move between phases.

---

## 5. Mandatory Learning and Teaching Protocol

For every phase, follow this process:

1. Explain the objective.
2. Explain the concepts involved.
3. Explain the technologies selected.
4. Explain important algorithms.
5. Explain the architecture.
6. Implement the current phase.
7. Explain important code and functions.
8. Run tests and experiments.
9. Generate learning documentation.
10. Present the results and stop.

Do not simply produce code and tell me that it works.

I should be able to explain the implementation myself.

### Important concepts

Explain concepts in an accessible manner using examples from commercial contracts wherever possible.

Avoid unnecessarily complicated mathematical explanations, but explain formulas and algorithms when they are important.

Explain the reasoning behind engineering decisions instead of simply listing technologies.

---

## 6. Technology Transparency — No Black-Box Implementation

This is one of the most important requirements.

Whenever you introduce, install, configure or use an important library, framework, API, tool or external service, explain it.

### A. Installation and environment

For every new major dependency, explain:

- What it is.
- Why we need it.
- Which package or service is being used.
- The installation command.
- Which Python environment is active.
- Where it is installed.
- Its installed version.
- Its important dependencies.
- How to verify its installation.

For example, if you install LangGraph, explain the installation command, package, virtual environment, version and verification process.

Do not silently install major dependencies.

For existing dependencies, inspect their current status instead of reinstalling unnecessarily.

### B. Important functions, APIs and commands

Document important functions and methods actually used in the project.

Examples include:

**LangChain**
- .invoke()
- .stream()
- PromptTemplate
- ChatPromptTemplate

**LangGraph**
- StateGraph()
- add_node()
- add_edge()
- add_conditional_edges()
- compile()
- invoke()
- stream()

**Gemini**
- Model initialization.
- Generation configuration.
- Temperature.
- Max output tokens.
- Structured output.

**LangSmith**
- Tracing.
- Runs and traces.
- Evaluation.
- Relevant environment variables and configuration.

**PostgreSQL and pgvector**
- Vector storage.
- Embedding insertion.
- Similarity search.
- SQL operators.
- Indexing.

For every important function, explain:

1. What it does.
2. Why we use it.
3. Important arguments.
4. Return value.
5. A small example.
6. Where it is used in our project.
7. What happens when it executes.

These are examples, not mandatory dependencies. Only explain what is actually relevant.

Do not waste documentation space on trivial imports and ordinary variables.

### C. Internal working

Explain how the technologies work internally at the practical engineering level.

For example:

- How LangGraph maintains and passes state.
- How nodes execute.
- How graph compilation works.
- How conditional routing works.
- What happens during graph invocation.
- How LangChain sends prompts to models.
- How embeddings are generated and stored.
- How vector similarity search works.
- How BM25 calculates relevance.
- How LangSmith captures execution traces.
- How Gemini requests and responses are handled.

Distinguish documented framework behaviour from details that are not publicly observable.

Do not pretend to know hidden implementation details.

### D. Tool communication and architecture

Whenever multiple technologies interact, explain the data flow.

For example:

Application → LangGraph → Gemini → PostgreSQL → Retrieved Context → Generator → Evidence Verification.

Explain:

- Which component calls another.
- What information is passed.
- What format is used.
- What response is returned.
- How errors are handled.
- How execution is monitored.

Use architecture and sequence diagrams where useful.

### E. Practical visibility

Make important execution steps observable.

Where relevant:

- Display retrieved chunks.
- Display retrieval scores.
- Inspect intermediate outputs.
- Show graph execution paths.
- Inspect state transitions.
- Inspect prompts and model responses.
- Show relevant database queries.
- Explain how to access LangSmith traces.

Never expose API keys, secrets or sensitive contract information.

---

## 7. Documentation Requirements

Generate focused, technically useful learning PDFs for every major phase.

Do not create separate implementation guides or practical lab guides.

### A. Learning and Revision PDF

The PDF should contain:

1. Core concepts.
2. Technology selection and architecture.
3. Installation and environment setup.
4. Important functions, APIs and commands.
5. Important parameters and their meaning.
6. Internal working of relevant technologies.
7. Actual project implementation and data flow.
8. Algorithms and mathematical intuition.
9. Evaluation methodology and metrics.
10. Common mistakes and limitations.
11. Revision notes.
12. Interview questions and short answers.

The document should focus on the technologies actually encountered during that phase.

For example, if we use LangGraph, explain the relevant LangGraph functions and execution model.

If we use LangSmith, explain its tracing mechanism and how we inspect traces.

Do not create a generic tutorial covering every feature of these frameworks.

### B. Evaluation Report

Maintain a separate evaluation report containing:

- Evaluation methodology.
- Dataset details.
- Ground-truth methodology.
- Metrics.
- Experimental configuration.
- Baselines.
- Actual results.
- Interpretation.
- Error analysis.
- Limitations.

Never fabricate experimental results.

### C. Source files

Retain the Markdown source of every generated PDF.

Keep evaluation scripts and experiment results organized.

### D. PDF quality

PDFs must have:

- Clear headings.
- Consistent formatting.
- Readable code blocks.
- Tables where useful.
- Architecture diagrams.
- Mathematical formulas where appropriate.
- Revision summaries.

Avoid unnecessary length and repetition.

---

## 8. Project Documentation and Tracking

Maintain:

**LEARNING_TRACKER.md**

Track the concepts I need to understand in each phase.

**TECH_STACK_NOTES.md**

For every important technology introduced, record:

- Name.
- Purpose.
- Installation method.
- Version.
- Where it is used.
- Important APIs.
- Related dependencies.
- Official documentation links.

**EXPERIMENT_LOG.md**

Record experiments, configurations, metrics and actual results.

**PHASE_STATUS.md**

Record completed, pending and approved phases.

Keep these documents updated as the project evolves.

---

## 9. Code Quality and Engineering Standards

- Keep code modular.
- Use meaningful names.
- Avoid unnecessary abstractions.
- Maintain reproducibility.
- Use configuration files appropriately.
- Handle errors explicitly.
- Write tests for important components.
- Keep dependencies documented.
- Never hardcode API keys.
- Avoid logging confidential contract content.
- Record actual execution results.
- Do not claim an evaluation passed without running it.

Prioritize correctness, explainability and maintainability.

---

## 10. Mandatory Phase-Gating Protocol

After completing every phase:

1. Present what was implemented.
2. Explain the architecture.
3. Explain important technologies and APIs.
4. Explain internal execution flow.
5. Present actual tests and results.
6. Provide the generated learning PDF.
7. Provide the evaluation report where applicable.
8. Identify what I should study.
9. Identify limitations and unresolved issues.

Then STOP.

Do not start the next phase automatically.

I will study the implementation with ChatGPT and independently inspect the code.

Only proceed when I explicitly authorize the next phase.

---

## 11. Most Important Objective

I am not measuring success by how quickly the application gets built.

I am measuring success by whether I can:

- Explain every important component.
- Understand why a technology was selected.
- Explain important functions and commands.
- Understand how the technologies interact.
- Inspect execution.
- Debug the implementation.
- Understand evaluation metrics.
- Defend experimental results.
- Explain the architecture in a technical interview.

Build the project with this objective throughout.

Wait for my phase-specific instructions before beginning implementation.

---
---

# Part 2: Operating Notes (maintained by Claude Code; not part of the master instructions)

## Owner's change of priority (2026-12-18) — overrides Part 1 where they conflict

The owner asked to finish the whole project in one day, keep every resume bullet, make no more PDFs and skip all teaching. So: no teaching protocol, no learning PDFs, no per-phase stops. Build, test, evaluate and record real results only. Still in force: the resume scope (§2), no fabricated results, tests, the environment and secrets rules below, and no commits or pushes. See the approval log in `PHASE_STATUS.md`.

## At session start and after every compaction

- Read `PHASE_STATUS.md` before doing anything. It is the record of which phases are complete, in progress and authorized.
- Never start a phase without the owner's explicit authorization, and record that authorization in the approval log in `PHASE_STATUS.md`.
- Keep `PHASE_STATUS.md`, `LEARNING_TRACKER.md`, `TECH_STACK_NOTES.md` and `EXPERIMENT_LOG.md` up to date as each phase progresses.

## Environment rules (from the Phase 0 audit, 2026-12-15)

- Do not use or change the Homebrew PostgreSQL 16 server on `127.0.0.1:5432`. It has no pgvector and holds another project's database.
- Do not use or change any existing Docker container or volume. They belong to other projects. Port `127.0.0.1:5433` is taken by another project's pgvector container. Port `5434` was free at audit time and is the proposed port for this project.
- Never install packages into the Anaconda `base` environment. This project gets its own isolated environment, chosen when the environment phase starts.
- Secrets go only in a `.env` file that git ignores. Never print, log or commit API keys, and never log confidential contract text.

## Git

- Do not commit unless the owner asks. Suggested convention: one commit per approved phase.
