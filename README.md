# 🧠 Sentiment Analysis with LLM Fine-Tuning (QLoRA)

Fine-tuning d'un Large Language Model (LLM) pour l'**analyse de sentiment** sur des données financières, en utilisant la technique **QLoRA** (Quantized Low-Rank Adaptation).

---

## 📋 Description

Ce projet explore le fine-tuning d'un modèle Llama pour classifier le sentiment de textes financiers en trois catégories :
- ✅ **Positive**
- ⚪ **Neutral**
- ❌ **Negative**

Le notebook compare les performances du modèle **avant** et **après** fine-tuning afin de mesurer l'impact de l'entraînement sur-mesure.

---

## 🏗️ Architecture & Pipeline

```
Dataset (all-data.csv)
       │
       ▼
  Preprocessing
  (train/test split par classe)
       │
       ▼
 LLM de base (Llama)
  ┌────┴────┐
  │  4-bit  │  ← BitsAndBytes Quantization
  │  QLoRA  │  ← LoRA Adapters (PEFT)
  └────┬────┘
       │
       ▼
  Fine-Tuning (SFTTrainer / TRL)
       │
       ▼
  Évaluation & Comparaison
  Avant ↔ Après Fine-Tuning
       │
       ▼
  Visualisations (Confusion Matrix, Accuracy par classe)
```

---

## 📁 Structure du Projet

```
sentiment-analysis-llm/
├── sentiment_analysis.ipynb   # Notebook principal
├── README.md                  # Ce fichier
└── all-data.csv               # Dataset (à fournir)
```

---

## ⚙️ Technologies utilisées

| Technologie | Rôle |
|---|---|
| 🤗 `transformers` | Chargement du modèle Llama |
| 🤗 `datasets` | Gestion du dataset |
| `peft` | LoRA / QLoRA (PEFT adapters) |
| `trl` | SFTTrainer pour le fine-tuning supervisé |
| `bitsandbytes` | Quantification 4-bit du modèle |
| `accelerate` | Accélération GPU |
| `scikit-learn` | Métriques d'évaluation |
| `matplotlib` / `seaborn` | Visualisations |
| `pandas` / `numpy` | Manipulation des données |

---

## 🚀 Installation

```bash
pip install transformers accelerate bitsandbytes pandas torch peft trl datasets scikit-learn matplotlib seaborn
```

> 💡 **Recommandé** : Exécuter sur Google Colab avec GPU T4 ou supérieur.

---

## 📊 Dataset

Le dataset utilisé est `all-data.csv`, un dataset de **sentiment financier** avec deux colonnes :

| Colonne | Description |
|---|---|
| `sentiment` | Label : `positive`, `neutral`, `negative` |
| `text` | Texte financier à analyser |

Le split est effectué avec **300 exemples par classe** pour l'entraînement et un échantillon de test équilibré.

---

## 🔧 Configuration QLoRA

```python
# Quantification 4-bit
BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True
)

# Adaptateurs LoRA
LoraConfig(
    lora_alpha=16,
    lora_dropout=0.1,
    r=64,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"]
)
```

---

## 🏋️ Paramètres d'entraînement

```python
TrainingArguments(
    num_train_epochs=3,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=1,
    optim="paged_adamw_32bit",
    learning_rate=2e-4,
    weight_decay=0.001,
    save_steps=100,
    logging_steps=25,
)
```

---

## 📈 Résultats

Le notebook génère une comparaison complète des performances :

- **Accuracy globale** avant et après fine-tuning
- **Rapport de classification** (precision, recall, F1) par classe
- **Matrice de confusion** visualisée
- **Accuracy par classe** (Positive / Neutral / Negative)

---

## 🧪 Utilisation du modèle

```python
from transformers import pipeline

pipe = pipeline(
    task="text-generation",
    model=model,
    tokenizer=tokenizer,
    max_new_tokens=1,
    do_sample=False,
)

result = pipe("The company reported record profits this quarter.")
print(result[0]['generated_text'])  # → "positive"
```

---

## 📌 Remarques

- Le notebook est conçu pour tourner sur **Google Colab** avec GPU activé (T4 recommandé)
- Le fine-tuning prend entre **30 et 60 minutes** selon le GPU disponible
- Le modèle fine-tuné est sauvegardé dans `./results/`
- Les prédictions avant/après sont exportées en CSV pour analyse

---

## 📄 Licence

Ce projet est à but éducatif. Le dataset `all-data.csv` provient de sources publiques de sentiment financier.
