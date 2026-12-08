# Relay Case Desk
**Marcello Fagotto & Kelvin Li · MIT Sloan 15.071 · Project 2**

A read-only complaint preparation agent for a bank’s card disputes and mortgage servicing desks. It prepares an attributed intake excerpt, case evidence, applicable policy, a proposed next step and a customer acknowledgment for staff to edit. Cases the agent flags as urgent, or for mismatched record ownership, receive no reply draft. A missed urgency cue can still produce a draft. Nothing is sent. Project 1 ranked desks; this standalone prototype starts with an intake narrative and a mock case reference. It does not invoke the Project 1 classifier.

[Both projects](../README.md) · [Project 1: complaint routing](../project1/README.md)

![Relay Case Desk with a fictional complaint on the left and cited records and an editable acknowledgment on the right](assets/reviewer-screen.png)

### Run locally
Use Python 3.10+; the default path uses only the standard library. From this directory:
```sh
python app.py                 # open http://127.0.0.1:8765
python agent.py example.json  # one packet as JSON
python evaluate.py            # rebuild results/metrics.json and cases.csv
python -m unittest -v         # scope, fallback, and output checks
```
In the interface, load F01, F02 and F03: the same complaint has two posted entries, one pending and one posted entry, or no records. Edit the narrative and rerun, inspect the cited handoff, then preview a reviewer disposition. No disposition is saved or sent.

### Architecture
A TF-IDF nearest-example retriever selects an illustrative runbook. A bounded controller checks priority language and selects a read-only mock ledger or servicing journal. Mismatched case IDs and ambiguous evidence stop ordinary processing. A controlled composer separates customer allegations (N1), matched records (R1…) and the policy action (P1). See [design and deployment](DESIGN.md) for the schema, decision order and known risks.

Optional: with a model already installed on a local Ollama server, run `python agent.py example.json --model MODEL_NAME` or set `RELAY_MODEL` before starting the UI. The local LLM orders evidence and drafts a cited **unverified reviewer question**. It cannot set the disposition. The benchmark used the offline agent; model quality was not evaluated.

### Evidence and boundaries
On 36 authored synthetic scenarios, exact next action: keyword default 9, text-only controller 13, record-aware agent 31. It missed two of six urgent cases. See [all outcomes](results/cases.csv) and [example packets](results/sample_outputs.json). These are scenario checks, not production accuracy. Use fictitious inputs only. Human urgency screening, independent case labeling and timed shadow review precede any operational use.
