# CampusDesk AI

**A student asks in Nigerian Pidgin, “I fit still apply on 12 June? Which paper I need carry?”**

The first bursary notice says applications close on 14 June. A later notice moves the deadline to **10 June 2027**. CampusDesk has to find that correction and still answer the question about documents.

> 12 June don pass the new deadline of 10 June 2027 [B-01]. You need the completed form, a copy of your student ID and your current tuition fee receipt [D-01].

This example illustrates the answer in Pidgin. The university and bursary are fictional. The app accepts English or Nigerian Pidgin, lets students correct a voice transcript before asking and shows the passages behind its answer.

**[Download the complete project](https://github.com/tega-ag/CampusDesk-AI/releases/download/v1.0.0/CampusDesk_Submission.zip)** · [Read the app code](app.py) · [Release notes](https://github.com/tega-ag/CampusDesk-AI/releases/tag/v1.0.0)

## Try it

Choose **CampusDesk_Submission.zip** under Assets. This file includes the trained classifier, eight notices, notebooks, evaluation records and technical report. GitHub’s automatic source archives omit the trained weights.

**Google Colab** — Extract a copy, upload `Open_CampusDesk.ipynb` to Colab and run its three cells in order. Select the intact submission ZIP when prompted. Open the private preview.

**macOS or Linux** — From the extracted `CampusDesk` directory, use Python 3.13 with internet access.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python app.py
```

Open the local Gradio URL. The first run downloads about 4 GB of model files. CPU responses can take over a minute. For voice input, try a WAV file of up to 30 seconds. Other formats may require FFmpeg.

| Try asking | What to check |
| --- | --- |
| I fit still apply on 12 June? Which paper I need carry? | Expand B-01 and D-01. Check the new date and the document list. |
| What is the acceptance fee? | The notices say applying is free. They give no fee for accepting an award. |
| I don submit. When result go come out? | Look for 25 June 2027 and G-01. |

## How it works

1. Whisper Small transcribes optional audio. Students can fix dates or numbers before submitting.
2. A fine-tuned DistilBERT classifier predicts the main intent. Character TF-IDF ranks all 16 passages so a question can span topics.
3. Qwen 2.5 drafts an answer from the top three passages. The app checks citation IDs and uses topic rules and reviewed bilingual wording for the final response.
4. Expandable evidence cards show the source text and flag the outdated deadline.

## What the tests showed

The 120 labelled questions span 36 families. Each family stays in one split, with 80 training, 20 validation and 20 test questions.

| Intent classifier | Test accuracy | Test macro-F1 |
| --- | ---: | ---: |
| TF-IDF + logistic regression | 70% | 0.6917 |
| DistilBERT | 85% | 0.8285 |

All three DistilBERT errors concerned acceptance fees. This small test set limits how widely the result applies.

The separate answer evaluation covered 12 English–Pidgin pairs. Run `python evaluation/score.py` in the extracted directory to recompute these results from the saved records.

| Measure | Result |
| --- | ---: |
| Mean evidence recall at 3 across 20 questions | 100% |
| Answers supported by the evidence | 19/20 |
| Missing information handled correctly | 8/8 |
| Pairs where both languages passed | 11/12 |
| Median CPU response time | 23.58 seconds |

Retrieval found the right passage for the Pidgin question about desk hours, but the answer gave the hours and then claimed they were missing. This shows why checking for contradictions matters even with perfect retrieval on this sample.

The qualitative judgements were AI-assisted. Four synthetic voice tests preserved the key facts. Real accents and background noise need separate testing. Use fictional details and consented recordings only. The runtime temporarily caches audio.

**Oghenetega Agadagba** · Generative AI with Hugging Face · The Incubator Hub
