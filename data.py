# coding=utf-8
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib
import os

# Set visualization style
sns.set(style="whitegrid")
matplotlib.rcParams['font.family'] = ['Arial Unicode MS', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False

# Path settings
DATA_PATH = './data.csv'     # Replace with your data file path
ENCODING = 'gbk'
OUT_DIR = './figs'
os.makedirs(OUT_DIR, exist_ok=True)

# Load data
df = pd.read_csv(DATA_PATH, encoding=ENCODING, names=["label", "text"], skiprows=1)
df["label"] = df["label"].astype(int)

# Derive auxiliary columns
df["lang"] = df["label"].apply(lambda x: "Chinese" if x < 6 else "English")
df["intensity"] = df["label"] % 3  # 0 = General, 1 = Medium, 2 = Strong

# === Plot 1: Distribution of all 12 sentiment classes === #
plt.figure(figsize=(10, 5))
ax = sns.countplot(data=df, x="label", palette="tab20")
plt.title("Distribution of 12 Sentiment Classes", fontsize=14)
plt.xlabel("Class ID", fontsize=12)
plt.ylabel("Sample Count", fontsize=12)

# Add value labels on top of bars
for container in ax.containers:
    ax.bar_label(container, fmt='%d', label_type='edge', fontsize=9, padding=2)

plt.tight_layout()
plt.savefig(f"{OUT_DIR}/01_class_distribution.png", dpi=300)
plt.close()

# === Plot 2: Language distribution pie chart === #
lang_counts = df["lang"].value_counts()
plt.figure(figsize=(6, 6))
colors = ["#4C72B0", "#55A868"]

plt.pie(
    lang_counts,
    labels=lang_counts.index,
    autopct="%.1f%%",
    startangle=90,
    colors=colors,
    textprops={'fontsize': 11}
)
plt.title("Language Distribution", fontsize=14)
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/02_language_pie.png", dpi=300)
plt.close()

# === Plot 3: Distribution of sentiment intensity levels === #
intensity_names = {0: "General", 1: "Medium", 2: "Strong"}
df["intensity_str"] = df["intensity"].map(intensity_names)

plt.figure(figsize=(8, 5))
ax = sns.countplot(
    data=df,
    x="intensity_str",
    order=["General", "Medium", "Strong"],
    palette="coolwarm"
)
plt.title("Distribution of Sentiment Intensity Levels", fontsize=14)
plt.xlabel("Intensity Level", fontsize=12)
plt.ylabel("Sample Count", fontsize=12)

# Add value labels to bars
for container in ax.containers:
    ax.bar_label(container, fmt='%d', label_type='edge', fontsize=9, padding=2)

plt.tight_layout()
plt.savefig(f"{OUT_DIR}/03_intensity_level.png", dpi=300)
plt.close()

# Final status output
print("✅ Analysis completed! Charts saved in ./figs/")
