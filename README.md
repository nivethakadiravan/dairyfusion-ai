# 🥛 DairyFusion AI: Yoghurt Cup Defect Detection & RAG Summaries

An end-to-end **Computer Vision + Retrieval-Augmented Generation** system for dairy quality inspection. A **YOLOv11** model detects and localises 12 classes (the cup + 11 defects) in yoghurt-cup images. A **RAG pipeline** (knowledge base → embeddings → FAISS → LLM) then turns the detections into a grounded, natural-language inspection summary with a PASS / REVIEW / REJECT verdict, all inside a **Streamlit** app.

**Domain:** Dairy manufacturing · Computer Vision · Generative AI

```
image ─► YOLOv11 ─► detections (class, confidence, box, location in cup)
                         │
                         ├─► rule-based verdict (PASS / REVIEW / REJECT)
                         │
                         └─► retrieval query ─► FAISS semantic search over the defect knowledge base
                                                      │
                                 detections + verdict + retrieved context ─► LLM ─► inspection summary
                                                                                      │
                                                                     faithfulness check ─► report download
```

---

## Results

| Metric | Test (27 images) | Validation (69 images) |
|---|---|---|
| **mAP@0.5** | **92.7%** | **79.6%** |
| mAP@0.5:0.95 | 63.4% | 51.9% |
| Precision | 92.5% | 89.6% |
| Recall | 83.1% | 71.3% |
| F1-score | 87.6% | 79.4% |
| Detection accuracy¹ | **92.6%** | 83.2% |
| Image accuracy² | 85.2% | 69.6% |

¹ Ground-truth boxes found with the correct class at IoU ≥ 0.5 (confidence 0.25).
² Images whose predicted set of defect classes exactly matches the ground truth.

**The 75% target is met on both splits.** Model: YOLOv11n (2.6 M parameters), transfer learning from COCO weights, trained on CPU. Best checkpoint at epoch 12. See [`notebooks/02_train_yolov11_colab.ipynb`](notebooks/02_train_yolov11_colab.ipynb) to train a larger model on a free GPU.

**Per class (validation):** dust particle, eyelash, insect, plastic particle, residue and water bubble reach mAP@0.5 = 1.00. **Hair (0.40), overfill (0.21) and underfill (0.38)** are weakest. Overfill and underfill are the rarest classes (20 and 21 boxes in the whole dataset), and hairs are thin, long, low-contrast objects. These are the first targets for more data or a larger model.

**RAG:** 27 of 27 test-set summaries passed the faithfulness check (no invented defects, no detected defect left out, verdict stated). See [`notebooks/03_evaluation_and_rag.ipynb`](notebooks/03_evaluation_and_rag.ipynb).

![Predictions vs ground truth](reports/figures/pred_vs_gt_test.png)

## Project structure

```
dairyfusion-ai/
├── app.py                              # Streamlit app (6 pages)
├── src/
│   ├── config.py                       # paths, 12 class names
│   ├── preprocess.py                   # validation + polygon→box conversion + clean dataset
│   ├── eda.py                          # EDA charts & statistics
│   ├── train.py                        # YOLOv11 transfer learning + augmentation
│   ├── evaluate.py                     # P / R / F1 / mAP / accuracy, confusion matrix, charts
│   ├── detect.py                       # inference, defect location, verdict, annotated image
│   ├── rag.py                          # knowledge base chunks, embeddings, FAISS, retrieval
│   └── llm.py                          # LLM summary (Groq / Gemini / OpenAI / Ollama), faithfulness check
├── data/
│   ├── raw/archive.zip                 # original Kaggle/GUVI dataset (YOLO format)
│   └── processed/                      # cleaned dataset: train/val/test images + labels, data.yaml
├── models/best.pt                      # trained YOLOv11 weights (5.5 MB)
├── knowledge_base/defect_knowledge_base.json   # 12 classes + 5 inspection guidelines
├── notebooks/
│   ├── 01_preprocessing_and_eda.ipynb
│   ├── 02_train_yolov11_colab.ipynb    # GPU training on Google Colab
│   └── 03_evaluation_and_rag.ipynb
├── reports/
│   ├── metrics.json · eda_summary.json · retrieval_eval.json
│   └── figures/                        # 18 charts (EDA, training curves, confusion matrices, …)
├── sample_images/                      # one test image per defect, for the demo
├── requirements.txt
└── .env.example                        # LLM API keys (optional)
```

## Setup & run

**Prerequisites:** Python 3.10+.

```bash
git clone https://github.com/nivethakadiravan/dairyfusion-ai.git
cd dairyfusion-ai
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt   # includes PyTorch, so it takes a few minutes

# (optional) LLM key for AI-written summaries
cp .env.example .env              # add a free GROQ_API_KEY or GEMINI_API_KEY

streamlit run app.py
```

The trained model, cleaned labels and reports are in the repo, so the app works straight away. The cleaned **images** aren't committed, because they are copies of the raw data. They are rebuilt from `data/raw/archive.zip` automatically on the app's first run, or with `python -m src.preprocess` (about 2 seconds). To rebuild everything from the raw data:

```bash
python -m src.preprocess          # data/raw/archive.zip -> data/processed/
python -m src.eda                 # charts -> reports/figures/
python -m src.train               # YOLOv11 training (GPU / Apple MPS / CPU picked automatically)
python -m src.evaluate            # metrics -> reports/metrics.json
python -m src.rag                 # build the FAISS index + retrieval self-test
```

**About the LLM.** The summary step works with any of these. Groq and Gemini have free tiers.

| Provider | `.env` key | Get a key |
|---|---|---|
| Groq | `GROQ_API_KEY` | https://console.groq.com/keys |
| Google Gemini | `GEMINI_API_KEY` | https://aistudio.google.com/apikey |
| OpenAI | `OPENAI_API_KEY` | https://platform.openai.com |
| Ollama (local) | `LLM_PROVIDER=ollama` | https://ollama.com |

With no key, the app writes a **template summary** made only from the retrieved knowledge-base text. It's always faithful, so the demo never breaks. You can also paste a key in the app's sidebar for the current session.

## 1. Data collection & preprocessing

[`src/preprocess.py`](src/preprocess.py) · [`notebooks/01_preprocessing_and_eda.ipynb`](notebooks/01_preprocessing_and_eda.ipynb)

| Split | Images | Boxes |
|---|---|---|
| train | 393 | 864 |
| val | 69 | 155 |
| test | 27 | 54 |

All images are 640×640 RGB. **12 classes:** cup, dustparticle, eyelash, foam, hair, insect, overfill, plasticparticle, residue, underfill, waterbubble, waterlayer.

**Validation checks:** every image is readable, every image has a label file, class IDs are 0–11, coordinates are within [0, 1], and there are no degenerate or duplicate boxes. No issues were found.

**The main fix: mixed label formats.** cup, overfill, underfill and waterlayer were annotated as **segmentation polygons** (39–200+ values per row), while the other 8 defects are **boxes** (5 values). Ultralytics' detection loader mis-reads files that mix the two. It treats a box row as two polygon points, which silently corrupts the boxes. All **566 polygons were converted to enclosing bounding boxes** before training. The original `data.yaml` also held a Windows path (`C:\Users\...`), so a portable one is written.

**Resizing, normalisation and augmentation** are applied on the fly during training: letterbox to 640, pixels / 255, horizontal and vertical flips, ±10° rotation, ±50% scale, ±10% translation, HSV colour jitter, and mosaic (switched off for the last epochs).

## 2. Exploratory data analysis

| Finding | Detail |
|---|---|
| Class imbalance | cup 489 · plasticparticle 88 · residue 80 · foam 67 · insect 67 · waterbubble 62 · dustparticle 58 · hair 49 · eyelash 36 · waterlayer 36 · underfill 21 · **overfill 20** (4.4× imbalance among defects) |
| Defect categories | physical contaminants 298 · liquid conditions 245 · fill level 41 |
| Object size | insect, dust and eyelash are about **35–45 px** (around 0.4% of the image). Overfill, underfill and waterlayer cover **25–45%** of the image. That is a 100× size range, so full 640 px resolution is kept |
| Locations | defects cluster in the centre of the frame, on the yoghurt surface. Cups are consistently centred |
| Multiple defects | 72 images contain more than one defect |

![Class distribution](reports/figures/01_class_distribution.png)
![Sample annotations](reports/figures/06_sample_annotations.png)

## 3. YOLOv11 training & evaluation

[`src/train.py`](src/train.py) · [`src/evaluate.py`](src/evaluate.py)

- **Transfer learning:** training starts from COCO-pretrained `yolo11n.pt` and fine-tunes all layers on the yoghurt images.
- **Settings:** image size 640, batch 16, SGD/auto optimiser, early stopping. The device is picked automatically: CUDA, then Apple MPS, then CPU.
- **Evaluation:** Precision, Recall, F1, mAP@0.5, mAP@0.5:0.95, per class and overall, on validation *and* the untouched test set. Also a confusion matrix, PR and F1 curves, and a side-by-side comparison of predictions and ground truth.

![Training curves](reports/figures/training_curves.png)
![Per-class metrics](reports/figures/per_class_metrics_val.png)

## 4. RAG defect summary generation

[`src/rag.py`](src/rag.py) · [`src/llm.py`](src/llm.py) · [`knowledge_base/defect_knowledge_base.json`](knowledge_base/defect_knowledge_base.json)

1. **Knowledge base:** a structured JSON entry for each of the 12 classes, with display name, category, **severity** (critical, major, minor), description, visual cues, possible causes, risk and recommended action. There are also 5 inspection guidelines: severity policy, foreign bodies, fill level, location and confidence.
2. **Chunking:** each class is split into 3 focused chunks (overview, causes and risk, action). With the guidelines, that makes **41 documents**.
3. **Embeddings:** `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions). If the model can't be downloaded, TF-IDF is used instead so the app still runs offline.
4. **Vector database:** **FAISS** `IndexFlatIP` over normalised vectors, which is exact cosine search.
5. **Retrieval query:** built from each detected class plus its detection information, for example *"Insect detected in yoghurt cup (1 instance, location: centre of the cup, confidence 0.88). What causes it, what is the risk…"*. The guidelines are retrieved too, and the confidence guidance is added whenever a detection is below 0.70.
6. **Generation:** the LLM receives **only** the detections, the fixed verdict and the retrieved chunks. Its instructions say: mention no defect that wasn't detected, don't change the verdict, and flag low-confidence detections.
7. **Faithfulness check:** after generation, the summary is scanned for any defect name that was not detected, any detected defect it leaves out, and whether the verdict is stated. A deliberately corrupted summary is caught, as shown in notebook 03.

**Verdict rules** are deterministic, so the LLM can't override them:
- **Critical** (insect, hair, eyelash, plastic) → **REJECT** + quarantine + escalate
- **Major** (dust, residue, overfill, underfill) → **REJECT**
- **Minor** (foam, water bubble, water layer) → **REVIEW**
- **None** → **PASS**

## 5. Streamlit app

`streamlit run app.py`

| Page | Features |
|---|---|
| 🔍 **Inspect image** | Upload an image or pick a sample. Shows the original and the prediction side by side (boxes coloured by severity), the verdict, a detections table (class, confidence, severity, category, location, size), the **RAG summary** with its faithfulness badge, the retrieved chunks with similarity scores, and the exact prompt. **Downloads:** a Markdown report, or a ZIP with the report, the detections as JSON and the annotated image |
| 📦 **Batch inspection** | Inspect many images or the whole test set. Shows verdict counts, a results table (CSV download) and an annotated gallery |
| 📊 **Session insights** | Most frequently detected defects, category and severity breakdown, confidence by class, where in the cup defects appear, and the verdict split |
| 📈 **Model performance** | mAP, P, R, F1, accuracy, per-class chart, confusion matrix, PR curve, training curves, predictions vs ground truth |
| 🗂️ **Dataset EDA** | Interactive class distribution, categories, box sizes, defect-location heat map |
| 📚 **Knowledge base** | Browse the knowledge base and run semantic search against the vector store |

The sidebar holds the confidence-threshold slider and the LLM provider choice, with an optional session-only API key.

## Insights

- **Detection quality:** small foreign bodies (dust, eyelash, insect, plastic) are detected very reliably (validation mAP@0.5 = 1.00), even though they're only about 40 px across.
- **Hardest classes:** hair (thin, long, low contrast) and the rare fill-level classes, overfill and underfill. On the test image, an overfilled cup was detected as a water layer. Both appear as a large glossy surface.
- **Data, not model size, is the bottleneck:** overfill and underfill have only about 20 examples each. Collecting more of them would help the most.
- **Faithful summaries:** separating the verdict (rules), the facts (detections) and the knowledge (retrieval) keeps the LLM output grounded. 100% of test summaries passed the faithfulness check.

## Notes

- The knowledge-base severity levels and actions are illustrative inspection rules written for this project from general dairy quality-control practice. They are not a regulatory standard.
- The retrieval self-test in `reports/retrieval_eval.json` was generated with the TF-IDF fallback, because the sentence-transformers model couldn't be downloaded in the build environment. Run `python -m src.rag` with internet access to regenerate it with real embeddings. The app filters retrieval by detected class, so summaries always use the correct defect's documents either way.
