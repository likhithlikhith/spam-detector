import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

print("=" * 55)
print("       📧 SPAM EMAIL DETECTOR — ML Comparison")
print("=" * 55)

# ─── Load Data ────────────────────────────────────────────
df = pd.read_csv("spam_data.csv")
print(f"\n📊 Dataset loaded: {len(df)} messages")
print(f"   Spam : {len(df[df.label=='spam'])}")
print(f"   Ham  : {len(df[df.label=='ham'])}")

# ─── Prepare Data ─────────────────────────────────────────
X = df["message"]
y = df["label"]

# Convert text to numbers using TF-IDF
vectorizer = TfidfVectorizer(stop_words="english", lowercase=True)
X_vec = vectorizer.fit_transform(X)

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X_vec, y, test_size=0.2, random_state=42
)

# ─── Model 1: Naive Bayes ─────────────────────────────────
print("\n─── Training Model 1: Naive Bayes ───")
nb_model = MultinomialNB()
nb_model.fit(X_train, y_train)
nb_pred = nb_model.predict(X_test)
nb_acc  = accuracy_score(y_test, nb_pred)
print(f"✅ Naive Bayes Accuracy : {nb_acc*100:.1f}%")

# ─── Model 2: Random Forest ───────────────────────────────
print("\n─── Training Model 2: Random Forest ───")
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)
rf_pred = rf_model.predict(X_test)
rf_acc  = accuracy_score(y_test, rf_pred)
print(f"✅ Random Forest Accuracy: {rf_acc*100:.1f}%")

# ─── Winner ───────────────────────────────────────────────
print("\n" + "=" * 55)
if nb_acc > rf_acc:
    print(f"🏆 WINNER: Naive Bayes ({nb_acc*100:.1f}%)")
    best_model = nb_model
elif rf_acc > nb_acc:
    print(f"🏆 WINNER: Random Forest ({rf_acc*100:.1f}%)")
    best_model = rf_model
else:
    print(f"🤝 TIE! Both scored {nb_acc*100:.1f}%")
    best_model = rf_model
print("=" * 55)

# ─── Detailed Report ──────────────────────────────────────
print("\n📋 Naive Bayes — Detailed Report:")
print(classification_report(y_test, nb_pred))

print("📋 Random Forest — Detailed Report:")
print(classification_report(y_test, rf_pred))

# ─── Confusion Matrix Chart ───────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(16, 4))
fig.suptitle("Spam Detector — Model Comparison", fontsize=14, fontweight="bold")

# Confusion matrix - Naive Bayes
cm_nb = confusion_matrix(y_test, nb_pred, labels=["spam","ham"])
sns.heatmap(cm_nb, annot=True, fmt="d", cmap="Purples",
            xticklabels=["spam","ham"], yticklabels=["spam","ham"], ax=axes[0])
axes[0].set_title(f"Naive Bayes\nAccuracy: {nb_acc*100:.1f}%")
axes[0].set_ylabel("Actual")
axes[0].set_xlabel("Predicted")

# Confusion matrix - Random Forest
cm_rf = confusion_matrix(y_test, rf_pred, labels=["spam","ham"])
sns.heatmap(cm_rf, annot=True, fmt="d", cmap="Greens",
            xticklabels=["spam","ham"], yticklabels=["spam","ham"], ax=axes[1])
axes[1].set_title(f"Random Forest\nAccuracy: {rf_acc*100:.1f}%")
axes[1].set_ylabel("Actual")
axes[1].set_xlabel("Predicted")

# Accuracy comparison bar chart
models = ["Naive Bayes", "Random Forest"]
scores = [nb_acc * 100, rf_acc * 100]
colors = ["#7C3AED", "#10B981"]
bars = axes[2].bar(models, scores, color=colors, width=0.4)
axes[2].set_ylim(0, 110)
axes[2].set_ylabel("Accuracy %")
axes[2].set_title("Model Accuracy Comparison")
for bar, score in zip(bars, scores):
    axes[2].text(bar.get_x() + bar.get_width()/2,
                 bar.get_height() + 1,
                 f"{score:.1f}%", ha="center", fontweight="bold")

plt.tight_layout()
plt.savefig("spam_results.png")
plt.show()
print("\n📊 Charts saved as spam_results.png")

# ─── Live Testing ─────────────────────────────────────────
print("\n" + "=" * 55)
print("       🔍 TEST YOUR OWN MESSAGES")
print("  Type a message to check if it's spam or not")
print("  Type 'quit' to exit")
print("=" * 55)

while True:
    print()
    msg = input("📩 Enter message: ").strip()
    if msg.lower() == "quit":
        print("👋 Goodbye!")
        break
    if not msg:
        print("⚠️  Please enter a message!")
        continue

    msg_vec = vectorizer.transform([msg])

    nb_result = nb_model.predict(msg_vec)[0]
    nb_prob   = nb_model.predict_proba(msg_vec)[0]
    rf_result = rf_model.predict(msg_vec)[0]
    rf_prob   = rf_model.predict_proba(msg_vec)[0]

    print("\n┌─────────────────────────────────────┐")
    nb_emoji = "🚨 SPAM" if nb_result == "spam" else "✅ NOT SPAM"
    rf_emoji = "🚨 SPAM" if rf_result == "spam" else "✅ NOT SPAM"
    nb_conf  = max(nb_prob) * 100
    rf_conf  = max(rf_prob) * 100
    print(f"│ Naive Bayes  : {nb_emoji} ({nb_conf:.1f}% sure)")
    print(f"│ Random Forest: {rf_emoji} ({rf_conf:.1f}% sure)")

    if nb_result == rf_result:
        print(f"│ 🤝 Both agree: {nb_emoji}")
    else:
        print(f"│ ⚔️  Models disagree!")
    print("└─────────────────────────────────────┘")