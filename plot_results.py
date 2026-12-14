import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

plt.rcParams["figure.dpi"] = 300
sns.set_theme(style="whitegrid")

# ---------------------------------------------------------
# FIG 1 & FIG 2: COMPONENT EVALS (HARI 1 - SCIFACT CRITIC)
# ---------------------------------------------------------
df_critic = pd.read_csv("critic_eval_summary.csv")
df_critic["JSON Valid Num"] = df_critic["JSON Validity"].str.rstrip("%").astype(float) / 100.0

fig, ax = plt.subplots(figsize=(8.5, 4.5))
x = np.arange(len(df_critic))
w = 0.25

b1 = ax.bar(x - w, df_critic["Accuracy"], w, label="Accuracy", color="#2563EB")
b2 = ax.bar(x, df_critic["Macro-F1"], w, label="Macro-F1", color="#059669")
b3 = ax.bar(x + w, df_critic["JSON Valid Num"], w, label="JSON Validity", color="#D97706")

for bars in [b1, b2, b3]:
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.2%}", ha="center", va="bottom", fontsize=8)

ax.set_xticks(x)
ax.set_xticklabels(["Base\nZero-Shot", "Base\nFew-Shot + CoT", "QLoRA Fine-Tuned\n(Ours)"])
ax.set_ylim(0, 1.08)
ax.set_ylabel("Score")
ax.set_title("Perbandingan Performa Critic Agent pada SciFact Test Set (n=120)")
ax.legend(loc="upper left")
plt.tight_layout()
plt.savefig("fig1_critic_comparison.png")
plt.close()

# Fig 2: Confusion Matrix 3 Metode
with open("critic_eval_predictions.json", "r", encoding="utf-8") as f:
    preds = json.load(f)

labels = ["SUPPORTED", "REFUTED", "NOT_ENOUGH_INFO"]
short_lbl = ["SUP", "REF", "NEI"]

fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
for ax, p in zip(axes, preds):
    cm = confusion_matrix(p["y_true"], p["y_pred"], labels=labels)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=short_lbl, yticklabels=short_lbl, ax=ax)
    ax.set_title(p["method"], fontsize=10)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")

plt.suptitle("Confusion Matrix Verifikasi Klaim Critic Agent (SciFact)", fontsize=12, y=1.02)
plt.tight_layout()
plt.savefig("fig2_critic_confusion_matrix.png", bbox_inches="tight")
plt.close()

# ---------------------------------------------------------
# FIG 3: END-TO-END EVALS (HARI 3 - LLM-AS-A-JUDGE)
# ---------------------------------------------------------
df_e2e = pd.read_csv("e2e_eval_summary.csv")
metrics = ["Faithfulness (1-5)", "Citation Accuracy (1-5)", "Completeness (1-5)", "Overall Avg (1-5)"]

fig, ax = plt.subplots(figsize=(8.5, 4.5))
x = np.arange(len(metrics))
w = 0.34

vals_naive = df_e2e.iloc[0][metrics].values.astype(float)
vals_multi = df_e2e.iloc[1][metrics].values.astype(float)

b1 = ax.bar(x - w / 2, vals_naive, w, label="Single-Agent Naive RAG", color="#94A3B8")
b2 = ax.bar(x + w / 2, vals_multi, w, label="Multi-Agent + QLoRA Critic", color="#2563EB")

for bars in [b1, b2]:
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.08, f"{h:.2f}", ha="center", va="bottom", fontsize=9)

ax.set_xticks(x)
ax.set_xticklabels(["Faithfulness", "Citation\nAccuracy", "Completeness", "Overall\nAverage"])
ax.set_ylim(0, 5.6)
ax.set_ylabel("Skor LLM-as-a-Judge (1 - 5)")
ax.set_title("Evaluasi End-to-End: Single-Agent Naive RAG vs Multi-Agent + QLoRA Critic (n=12)")
ax.legend(loc="lower right")
plt.tight_layout()
plt.savefig("fig3_e2e_comparison.png")
plt.close()

print("Selesai! 3 gambar berhasil dibuat: fig1_critic_comparison.png, fig2_critic_confusion_matrix.png, fig3_e2e_comparison.png")