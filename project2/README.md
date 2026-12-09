# Project 2 · Relay Case Desk

**Marcello Fagotto and Kelvin Li · MIT Sloan 15.071** · [Both projects](../README.md)

A reviewer at a fictional bank receives a complaint and must decide what to check and how to acknowledge it. Relay retrieves an internal procedure and matched mock records; a language model reads the **entire complaint**, the evidence and the procedure. It writes an acknowledgment, asks for manual review, or flags urgency. The reviewer checks the draft against the evidence and compares it with a fixed template. Nothing is sent to a customer.

[See the reviewer screen](assets/reviewer-screen.png) · [Try two cases in ChatGPT](TRY_CHATGPT.md)

### Try the prototype

From the repository root, with Python 3.10+ (no packages required):

```sh
cd project2
python app.py
```

Open **http://127.0.0.1:8765**. Select **F02** and choose one of the following:

- **View recorded ChatGPT example:** instant, no key. Five curated illustrations prepared in ChatGPT during development are labeled as replays. Editing the complaint invalidates a replay.
- **Use my ChatGPT account instead:** copy the generated prompt into ChatGPT, paste its JSON response into Relay, and click **Import response**. This works on new wording without an API key. The app validates the case and citations; it cannot verify who produced pasted text.
- **Generate with OpenAI API:** set `OPENAI_API_KEY` in the server environment **before** starting the app. Optionally set `RELAY_OPENAI_MODEL` (default: `gpt-4.1-mini`). Clicking the button sends the displayed fictional material to OpenAI and may incur API charges. Keys stay on the server. An API failure shows an error, never a substitute template.

[Architecture and limits](DESIGN.md). Try **F01 → F02 → F03**: the same train-ticket complaint has two posted entries, one pending entry, or no records. Next try **F22**, where a home sale at dawn calls for escalation despite an applied payment. Edit the narrative to test unfamiliar wording. Use fictional inputs only.

### What the external test changed

Use Relay only after a reviewer confirms the complaint is in scope. On 3,080 Banking77 questions, the frozen retriever selected the card procedure for 39/40 duplicate-charge questions but also 1,094/3,040 other intents. [Research report, 24-case drafting exercise and reproducible results](research/README.md). The app now checks explicit dollar amounts against cited records before showing a model draft.

### Reproduce and evaluate

```sh
python -m unittest -v
python evaluate.py                            # original action-choice benchmark
python evaluate_drafts.py > review.csv         # labeled replays; no API calls
python evaluate_drafts.py --live --cases F01 F02 F03 F22 > live-review.csv
```

The **31/36** result measures the original rules' next-action choices on authored cases, **not** model drafting accuracy. The [paired review sheet](results/draft_review.csv) distinguishes replays, withheld cases, and untested cases. For a prospective comparison, freeze new complaints first, randomize response order, and have independent reviewers score grounding, missed urgency, unsupported promises and time to edit. Use the [pilot scoring guide](PILOT.md) to run that comparison. Neither blinded drafting quality nor real-world time savings have been measured.
