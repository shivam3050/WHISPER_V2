# Direct Speech-to-SQL: Voice-Driven File Search

> **Abstract:** Traditional voice-to-database systems use two separate models: first converting speech to text (ASR), and then converting text to SQL. This two-step approach is slow, uses double memory, and breaks easily if a single word is misheard. This project documents a research journey that started with Text-to-SQL, tested a Speech-to-Text-to-SQL pipeline, and finally achieved a single **Direct Speech-to-SQL** model that turns spoken audio directly into executable SQLite queries.

---

## 1. The Research Journey: How We Got Here

### Stage I: Text-to-SQL (The Baseline)

* **Goal:** Check if a tiny language model (`SLM_tiny`) can translate everyday file-search requests into valid SQLite queries.
* **Approach:** Fine-tuned `SLM_tiny` using LoRA (`r=8`) on custom command-to-SQL pairs.
* **Result:** The model learned folder paths, file extensions, and date math (`strftime`), proving small models can handle structured SQL—but it only worked with text.

### Stage II: Speech-to-Text-to-SQL (The Bottleneck)

* **Goal:** Add voice support by connecting `whisper-small` (Audio → Text) with `SLM_tiny` (Text → SQL).
* **Why It Failed:**
1. **Heavy & Slow:** Running two models back-to-back doubled RAM usage and added noticeable delay.



### Stage III: Direct Speech-to-SQL (The Breakthrough)

* **Core Idea:** Since Whisper already converts audio spectrograms into token sequences, skip the English text step and train Whisper’s decoder to output SQL directly.
* **How It Was Built:**
* **Synthetic Audio Dataset:** Used `gTTS` to convert **548+** text commands into 16kHz audio files paired directly with SQL queries.
* **Attention-Only LoRA (`r=32`, `alpha=64`):** Trained only the attention layers (`q_proj`, `v_proj`, `k_proj`, `out_proj`) so Whisper kept its audio understanding while learning SQL syntax.
* **Custom Label Masking:** Built a custom `DataCollator` with `-100` padding so the `<|endoftext|>` token wasn't masked out—fixing infinite output loops.


* **Current Limitation & Future Work:** The model is currently trained on synthetic `gTTS` audio, so accuracy may drop on real human speech with background noise or varied accents. In the next phase, the model will be fine-tuned on natural, real-world speech datasets to improve robustness.

---

## 2. Database Schema (`files`)

The model generates SQLite queries for a local file-index table:

| Column | Purpose |
| --- | --- |
| `original_path` | Full file path returned to the user |
| `lower_path` | Folder filtering (e.g., `'%whatsapp%'`, `'%downloads%'`) |
| `lower_name` | Filename keyword matching (e.g., `'%report%'`, `'%invoice%'`) |
| `ext` | File extension filter (e.g., `'pdf'`, `'png'`, `'jpg'`) |
| `last_modified` | Millisecond timestamp filtering via `strftime` |

---

## 3. Key Takeaways

* **One Model Instead of Two:** Fine-tuning just **2.84%** of `whisper-small` parameters replaces a full ASR + LLM pipeline.
* **Faster & Lighter:** Single-pass inference cuts latency and memory in half, making offline voice search practical.
* **Data Balance Matters:** Testing showed that unbalanced training examples (like repetitive date ranges) create output biases, highlighting the need for diverse query templates.

---

## 4. Tech Stack

* **Models:** `openai/whisper-small`, `SLM_tiny`
* **Training:** Hugging Face `transformers`, `peft` (LoRA), `accelerate`
* **Audio:** `librosa`, `gTTS`, `scipy`, `numpy`
* **Hardware:** Google Colab (T4 GPU)

---

## About the Author

**Shivam Kumar (NITP)** — *AI/ML Researcher & Full-Stack Developer*

Passionate about building efficient, edge-ready machine learning systems from the ground up. Rather than relying on heavy, off-the-shelf APIs, my work focuses on shrinking multimodal pipelines, understanding signal-level audio processing, and fine-tuning compact models (Whisper, SLMs) that can run fast and offline on real-world hardware.

* **Focus Areas:** Speech-to-SQL, Edge AI, Parameter-Efficient Fine-Tuning (LoRA), Digital Signal Processing
* **GitHub:** [github.com/shivam3050](https://github.com/shivam3050)
* **LinkedIn:** [linkedin.com/in/shivam-kumar-4b938224a](https://www.google.com/search?q=https://linkedin.com/in/shivam-kumar-4b938224a)
