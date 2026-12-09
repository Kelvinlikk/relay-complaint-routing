# Does Relay know when its playbook does not apply?

The complaint workflow starts with a consequential decision: whether the selected procedure applies at all. We tested that separately from the quality of the reply. The resulting recommendation is a reviewer-side pilot limited to complaints that staff independently confirm are in scope.

### 1. Test the initial retrieval step on independently labeled language

We used the entire published **Banking77 test split** (3,080 English utterances, 40 in each of 77 banking intents). The team mapped only `transaction_charged_twice` to Relay’s narrow card playbook. The other 76 labels are negative **proxies** for that playbook, not adjudicated facts about individual complaints. The test has no mortgage intent or account ledger. We ran the existing frozen retriever with no refit or threshold adjustment.

| All test questions | Selected card playbook | Selected something else |
|---|---:|---:|
| Duplicate-charge label | 39 | 1 |
| Other label | 1,094 | 1,946 |

This is **97.5% recall** and a **36.0% false-positive rate** (1,094/3,040). It tests procedure selection, not customer replies, payments or live traffic. Its equal counts per intent are not the mix at any particular bank. A false match is an upstream error, not a message sent.

### 2. Separate the model’s drafting decision from retrieval

A deterministic hash picked six questions from each of four intents (duplicate charge, pending card payment, card fee and unrecognized card payment). Order was shuffled and each row got an opaque ID. A ChatGPT assistant in the development conversation saw the narratives and proposed procedures, but not the per-row category column before its answers were recorded. The assistant knew the project scope, test design and candidate intents. It authored decisions, rationales and replies in one batch; code supplied packet IDs and source tags. This is a **manual, single-session diagnostic**, not 24 independent API invocations or a blinded human quality study. The public benchmark may occur in model training. No financial records were invented for these utterances.

- The retriever selected the card playbook on all 6 duplicate-charge questions and 10 of the 18 neighboring questions.
- The recorded model proposed an acknowledgment asking for evidence on all 6 duplicate-charge questions. On the other 18, it withheld the acknowledgment: 17 manual reviews and 1 escalation. Withholding measures scope restraint; the data cannot tell us whether the escalation was necessary.
- **Why this does not prove superiority:** selecting a playbook and authorizing a draft are different decisions. The sample is deliberately small and enriched for confusing intents. Correct scope does not imply correct phrasing: in B21, “after getting a duplicate card” adds timing that the complaint did not explicitly establish. A reviewer should remove that inference.

[By-intent counts](scope_by_intent.csv) · [All 24 decisions](draft_scope_scores.csv) · [Recorded outputs](saved_run.json)

### 3. Test whether a valid citation actually supports a dollar amount

All four intentionally faulty drafts cited real, case-matched source IDs. The previous validator accepted all four, including a transposition ($68 to $86) and an amount in a case with no records. The revised app checks explicit dollar amounts against **the matched records actually cited** before showing a draft. It rejected all four faulty variants and retained all four controls. These are development regression checks, not an estimated failure rate.

This is deliberately a narrow screen. It does not establish which transaction an amount belongs to, understand negation, or verify spelled-out amounts, deadlines, posting status or refunds. It may withhold a legitimate customer-reported amount that lacks record support. The reviewer still owns the decision.

[Before](amount_before.csv) · [After](amount_after.csv) · [Paired test cases](amount_audit.py)

### Research behind the decisions

| Source | What changed in Relay |
|---|---|
| [CFPB, Chatbots in consumer finance (2023), §§3.1.1 and 3.2](https://www.consumerfinance.gov/data-research/research-reports/chatbots-in-consumer-finance/) | The report describes missed disputes and difficulty reaching a person. We test similar banking intents and retain independent human escalation. The report does not endorse this prototype. |
| [Casanueva et al., Efficient Intent Detection with Dual Sentence Encoders (2020)](https://aclanthology.org/2020.nlp4convai-1.5/) and [PolyAI Banking77](https://huggingface.co/datasets/PolyAI/banking77) | Use independently labeled questions to challenge our team-authored scenarios; report denominators and distinguish retrieval from draft quality. Banking77 © PolyAI Limited, CC BY 4.0. We supply aggregate counts and derived decisions; download the original text from the publisher. |
| [Ribeiro et al., CheckList (ACL 2020)](https://aclanthology.org/2020.acl-main.442/) | Hold other evidence fixed and change one material detail. A pending posting should change the acknowledgment; an unsupported dollar amount should stop it. |
| [Rashkin et al., Measuring Attribution in Natural Language Generation Models (2023)](https://aclanthology.org/2023.cl-4.2/) | Separate the presence of a citation from whether it supports a specific claim. Add the dollar-amount check and retain human review for semantic claims. |

### Reproduction

From `project2/`, run `python research/benchmark.py` to download the pinned public CSV, verify its Git blob digest, and reproduce the counts and saved-response scoring. To use a previously downloaded copy, add `--csv /path/to/test.csv`. To inspect label-free input packets, add `--export-packets packets.json`. Replay does not invoke a model. For an independent replication, give fresh packets to a new model session without this document, prior outputs or labels; record the provider, version, prompts and unedited responses. Then have independent reviewers score factuality and time to edit using the [pilot protocol](../PILOT.md).

Run `python research/amount_audit.py` to reproduce the current amount check. To reproduce the before-condition, run the same script in a checkout using `drafting.py` from commit `81f83f430f1640f804b53e93cc2a70856ba56599`.
