<<<<<<< HEAD
import hashlib
import streamlit as st
=======

import hashlib
import streamlit as st
import requests

API_URL = "http://127.0.0.1:8001"
>>>>>>> api

st.set_page_config(
    page_title="QualiGlass AI",
    page_icon="🔍",
    layout="wide"
)

<<<<<<< HEAD
if "last_analyzed_image" not in st.session_state:
    st.session_state.last_analyzed_image = None

# Titre
st.title("QualiGlass AI")
st.write("Système intelligent de détection des défauts sur les bouteilles en verre.")
=======
# Initialisation de la session
if "last_analyzed_image" not in st.session_state:
    st.session_state.last_analyzed_image = None

if "result" not in st.session_state:
    st.session_state.result = None


# Titre
st.title("QualiGlass AI")
st.write(
    "Système intelligent de détection des défauts "
    "sur les bouteilles en verre."
)

>>>>>>> api

# État de l'API
st.subheader("État de l'API")

<<<<<<< HEAD
st.error("API non disponible — En attente du démarrage du serveur.")
=======
try:
    response = requests.get(f"{API_URL}/health", timeout=3)

    if response.status_code == 200:
        st.success("API disponible.")
    else:
        st.error("API non disponible.")

except requests.exceptions.RequestException:
    st.error("API non disponible — En attente du démarrage du serveur.")
>>>>>>> api


# Importation d'une image
st.subheader("Importer une image")

image = st.file_uploader(
    "Choisissez une image de bouteille",
    type=["jpg", "jpeg", "png"],
    accept_multiple_files=False
)

<<<<<<< HEAD
=======

>>>>>>> api
# Afficher l'image importée
if image is not None:
    st.success("Image importée avec succès !")

    st.image(
<<<<<<< HEAD
    image,
    caption="Image originale",
    use_column_width=True
    )



# Vérification et bouton d'analyse
if image is not None:

    # Récupérer le contenu de l'image
    image_bytes = image.getvalue()

    # Calculer son empreinte
    image_hash = hashlib.sha256(image_bytes).hexdigest()

    # Vérifier si elle a déjà été analysée
=======
        image,
        caption="Image originale",
        use_container_width=True
    )


# Vérification et bouton d'analyse
if image is not None:

    image_bytes = image.getvalue()

    image_hash = hashlib.sha256(image_bytes).hexdigest()

>>>>>>> api
    if image_hash == st.session_state.last_analyzed_image:

        st.warning("Cette image a déjà été analysée.")
        st.info("Veuillez importer une image différente.")

    else:
        if st.button("Analyser l'image"):

<<<<<<< HEAD
            st.session_state.last_analyzed_image = image_hash

            st.success("Image acceptée pour l'analyse.")
            st.info("L'analyse sera disponible lorsque l'API sera développée.")

=======
            try:
                files = {
                    "image": (
                        image.name,
                        image_bytes,
                        image.type
                    )
                }

                response = requests.post(
                    f"{API_URL}/predict",
                    files=files,
                    timeout=120
                )

                if response.status_code == 200:
                    result = response.json()

                    st.session_state.last_analyzed_image = image_hash
                    st.session_state.result = result

                    st.success("Analyse terminée avec succès !")

                else:
                    st.error(f"Erreur API : {response.status_code}")
                    st.write(response.text)

            except requests.exceptions.RequestException as error:
                st.error(f"Erreur de connexion : {error}")
>>>>>>> api


# Zone des résultats
st.divider()
st.subheader("Résultats de l'analyse")

<<<<<<< HEAD
if image is not None:
    st.caption("Les résultats apparaîtront ici après la connexion à l'API.")
=======
if st.session_state.result is not None:

    result = st.session_state.result

    st.write("Statut :", result["status"])
    st.write("Score d'anomalie :", result["anomaly_score"])
    st.write("Type de défaut :", result["defect_type"])

    if result.get("image"):
        st.image(result["image"])

    if result.get("mask"):
        st.image(result["mask"])

elif image is not None:
    st.caption("Les résultats apparaîtront ici après l'analyse.")

>>>>>>> api
else:
    st.warning("Veuillez importer une image pour commencer.")
