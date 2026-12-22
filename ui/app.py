
import hashlib
import base64

import streamlit as st
import requests
import numpy as np
import cv2


# Configuration
API_URL = "http://127.0.0.1:8001"

st.set_page_config(
    page_title="QualiGlass AI",
    page_icon="🔍",
    layout="wide"
)


# Initialisation de la session
if "last_analyzed_image" not in st.session_state:
    st.session_state.last_analyzed_image = None

if "result" not in st.session_state:
    st.session_state.result = None


# Fonction de décodage Base64
def decode_image(image_base64):

    if image_base64 is None:
        return None

    image_bytes = base64.b64decode(image_base64)

    image_array = np.frombuffer(
        image_bytes,
        dtype=np.uint8
    )

    image = cv2.imdecode(
        image_array,
        cv2.IMREAD_UNCHANGED
    )

    if image is None:
        raise ValueError("Impossible de décoder l'image.")

    # Conversion BGR vers RGB pour les images couleur
    if len(image.shape) == 3 and image.shape[2] == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    elif len(image.shape) == 3 and image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2RGBA)

    return image


# Titre
st.title("QualiGlass AI")

st.write(
    "Système intelligent de détection des défauts "
    "sur les bouteilles en verre."
)


# État de l'API
st.subheader("État de l'API")

try:
    response = requests.get(
        f"{API_URL}/health",
        timeout=3
    )

    if response.status_code == 200:
        st.success("API disponible.")
    else:
        st.error("API non disponible.")

except requests.exceptions.RequestException:
    st.error(
        "API non disponible — En attente du démarrage du serveur."
    )


# Importation d'une image
st.subheader("Importer une image")

image = st.file_uploader(
    "Choisissez une image de bouteille",
    type=["jpg", "jpeg", "png"],
    accept_multiple_files=False
)


if image is not None:

    image_bytes = image.getvalue()

    image_hash = hashlib.sha256(
        image_bytes
    ).hexdigest()

    st.success("Image importée avec succès !")

    # Affichage de l'image originale
    col1, col2 = st.columns(2)

    with col1:
        st.image(
            image_bytes,
            caption="Image originale",
            use_column_width=True
        )

    # Vérification si l'image a déjà été analysée
    if image_hash == st.session_state.last_analyzed_image:

        st.warning("Cette image a déjà été analysée.")

    else:

        if st.button("Analyser l'image"):

            try:
                files = {
                    "image": (
                        image.name,
                        image_bytes,
                        image.type
                    )
                }

                with st.spinner("Analyse en cours..."):

                    response = requests.post(
                        f"{API_URL}/predict",
                        files=files,
                        timeout=120
                    )

                if response.status_code == 200:

                    result = response.json()

                    st.session_state.result = result
                    st.session_state.last_analyzed_image = image_hash

                    st.success("Analyse terminée avec succès !")

                else:

                    st.error(
                        f"Erreur API : {response.status_code}"
                    )

                    st.write(response.text)

            except requests.exceptions.RequestException as error:

                st.error(f"Erreur de connexion : {error}")


# Résultats
st.divider()

st.subheader("Résultats de l'analyse")

DEFECT_LABELS = {
    "broken_large": "Cassure importante (broken_large)",
    "broken_small": "Petite cassure (broken_small)",
    "contamination": "Contamination (contamination)",
    "good": "Aucun défaut (good)",
}

if st.session_state.result is not None:

    result = st.session_state.result

    status = result.get("status")

    if status == "not_defective":
        st.success("Bouteille normale")

    elif status == "defective":
        st.error("Bouteille défectueuse")

    st.write(
        "Score d'anomalie :",
        result.get("anomaly_score")
    )

    defect_type = result.get("defect_type")
    st.write(
        "Type de défaut :",
        DEFECT_LABELS.get(defect_type, defect_type or "Aucun défaut")
    )

    # Affichage de l'overlay et du masque
    overlay = decode_image(result.get("image"))
    mask = decode_image(result.get("mask"))

    col1, col2 = st.columns(2)

    with col1:

        if overlay is not None:
            st.image(
                overlay,
                caption="Image avec overlay",
                use_column_width=True
            )

    with col2:

        if mask is not None:
            st.image(
                mask,
                caption="Masque du défaut",
                use_column_width=True
            )

elif image is not None:

    st.info("Cliquez sur Analyser l'image pour obtenir les résultats.")

else:

    st.warning("Veuillez importer une image pour commencer.")
