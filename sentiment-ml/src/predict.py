import joblib
import os
from colorama import Fore, Style, init

# Inicializar cores no Windows
init(autoreset=True)

MODEL_PATH = os.path.join("models", "sentiment_model.pkl")

def carregar_modelo():
    if not os.path.exists(MODEL_PATH):
        print(Fore.RED + "❌ Modelo não encontrado! Treine primeiro usando: python src/train.py")
        exit()
    return joblib.load(MODEL_PATH)

def analisar_sentimento(model, texto):
    pred = model.predict([texto])[0]
    return pred

def main():
    model = carregar_modelo()

    print("\n" + "="*40)
    print("   CLASSIFICADOR DE SENTIMENTOS".center(40))
    print("="*40 + "\n")
    print("Digite uma frase para analisar.")
    print("Digite 'sair' para encerrar.\n")

    while True:
        texto = input(Fore.CYAN + "👉 Sua frase: " + Style.RESET_ALL)

        if texto.lower().strip() == "sair":
            print(Fore.YELLOW + "\nEncerrando... 👋")
            break

        resultado = analisar_sentimento(model, texto)

        if resultado.lower() == "positivo":
            print(Fore.GREEN + "🟢 Sentimento detectado: POSITIVO\n")
        else:
            print(Fore.RED + "🔴 Sentimento detectado: NEGATIVO\n")

if __name__ == "__main__":
    main()
