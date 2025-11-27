import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score
import joblib
import matplotlib.pyplot as plt
import os

# Caminhos
DATA_PATH = os.path.join("data", "dataset.csv")
MODEL_PATH = os.path.join("models", "sentiment_model.pkl")
PERFORMANCE_PATH = os.path.join("models", "performance.png")

def main():
    # Carregar dataset
    df = pd.read_csv(DATA_PATH)

    X = df["text"]
    y = df["label"]

    # Dividir treino/teste
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Pipeline: vetoriza texto + Naive Bayes
    model = Pipeline([
        ("vectorizer", TfidfVectorizer()),
        ("classifier", MultinomialNB())
    ])

    # Treinar
    model.fit(X_train, y_train)

    # Avaliação
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    print(f"Accuracy: {acc * 100:.2f}%")

    # Salvar modelo
    os.makedirs("models", exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"Modelo salvo em: {MODEL_PATH}")

    # Gerar gráfico
    plt.bar(["Accuracy"], [acc])
    plt.ylim(0, 1)
    plt.title("Desempenho do Modelo")
    plt.savefig(PERFORMANCE_PATH)
    print(f"Gráfico salvo em: {PERFORMANCE_PATH}")

if __name__ == "__main__":
    main()
