# Relay: financial complaint operations

**Marcello Fagotto and Kelvin Li** · MIT Sloan School of Management · 15.071 The AI Edge

Relay studies two decisions a bank faces when a complaint arrives: **who should handle it, and what should that reviewer check first?** The projects address those questions separately. Both are available on this branch.

| | Project 1 · Predictive AI | Project 2 · Agentic AI |
|---|---|---|
| Start here | [Complaint routing](project1/README.md) | [Relay Case Desk](project2/README.md) |
| Decision | Recommend a specialist desk or hold the case for review. | Compare a template with a ChatGPT or OpenAI acknowledgment grounded in the complaint, records and playbook. |
| Try it | [Open the walkthrough source](demo/field-walkthrough.html) locally in a browser. | [Try two cases in ChatGPT](project2/TRY_CHATGPT.md) or run the app locally. |
| Check the evidence | [July routing audit](experiments/policy/july_queues.csv) · [Model card](docs/model-card.md) | [Scenario results](project2/results/cases.csv) · [Design and limitations](project2/DESIGN.md) |

**How they relate.** Project 1 evaluates routing against historical CFPB product labels. Project 2 starts from a complaint and fictional bank records; it runs independently of the classifier. Neither prototype transfers a live case or sends a customer reply.

### Run from a fresh clone

```sh
# Project 1: verify the published routing counts (from the repository root)
python verify.py

# Project 2: start the local reviewer interface (Python 3.10+)
cd project2
python app.py
```

Open <http://127.0.0.1:8765> after starting Case Desk. For full training and evaluation, follow the instructions in the relevant project guide above.
