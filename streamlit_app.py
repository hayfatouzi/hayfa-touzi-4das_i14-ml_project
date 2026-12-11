import requests
import streamlit as st

API_URL = "http://127.0.0.1:8000"

# ==========================================
# 1. CONFIGURATION DE LA PAGE
# ==========================================

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="🏦",
    layout="centered",
)

st.title("🏦 Customer Churn Prediction")
st.write("Prédire si un client risque de quitter la banque.")

# ==========================================
# 2. ETAT DE L'API
# ==========================================

st.sidebar.title("État du service")

try:
    response = requests.get(f"{API_URL}/health", timeout=3)

    if response.status_code == 200 and response.json().get("model_loaded"):
        st.sidebar.success("API opérationnelle")
        st.sidebar.success("Modèle chargé")
    else:
        st.sidebar.error("API indisponible")

except requests.exceptions.RequestException:
    st.sidebar.error("API inaccessible")

st.sidebar.write("FastAPI : port 8000")
st.sidebar.write("Streamlit : port 8501")

# ==========================================
# 3. FORMULAIRE DE SAISIE
# ==========================================

with st.form("prediction_form"):

    st.subheader("Informations du client")

    col1, col2 = st.columns(2)

    with col1:
        credit_score = st.number_input("Score de crédit", 300, 850, 650)

        gender = st.selectbox("Genre", ["Female", "Male"])

        age = st.slider("Âge", 18, 100, 42)

        tenure = st.slider("Ancienneté", 0, 10, 3)

        balance = st.number_input("Solde bancaire", 0.0, 300000.0, 50000.0)

    with col2:
        num_products = st.slider("Nombre de produits", 1, 4, 2)

        has_cr_card = st.selectbox("Carte de crédit", ["Oui", "Non"])

        is_active = st.selectbox("Client actif", ["Oui", "Non"])

        salary = st.number_input("Salaire estimé", 0.0, 500000.0, 75000.0)

    submitted = st.form_submit_button("Prédire")

# ==========================================
# 4. APPEL DE L'API FASTAPI
# ==========================================

if submitted:

    features = {
        "CreditScore": credit_score,
        "Gender": 0 if gender == "Female" else 1,
        "Age": age,
        "Tenure": tenure,
        "Balance": balance,
        "NumOfProducts": num_products,
        "HasCrCard": 1 if has_cr_card == "Oui" else 0,
        "IsActiveMember": 1 if is_active == "Oui" else 0,
        "EstimatedSalary": salary,
    }

    try:
        with st.spinner("Prédiction en cours..."):
            response = requests.post(
                f"{API_URL}/predict",
                json=features,
                timeout=10,
            )

        # Affichage du résultat
        if response.status_code == 200:
            prediction = response.json()["prediction"]

            st.subheader("Résultat de la prédiction")
            st.metric("Classe prédite", prediction)

            if prediction == 1:
                st.warning("Le client risque de quitter la banque.")
            else:
                st.success("Le client devrait rester dans la banque.")

        # Gestion des erreurs HTTP
        elif response.status_code == 422:
            st.error("Les données saisies sont invalides.")

        elif response.status_code == 500:
            st.error("Erreur interne du serveur FastAPI.")

        else:
            st.error(f"Erreur HTTP : {response.status_code}")

    except requests.exceptions.ConnectionError:
        st.error("API inaccessible. Veuillez démarrer FastAPI.")

    except requests.exceptions.Timeout:
        st.error("Le serveur met trop de temps à répondre.")

    except requests.exceptions.RequestException:
        st.error("Une erreur de communication est survenue.")
