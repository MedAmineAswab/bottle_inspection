import hashlib
import streamlit as st

st.set_page_config(
    page_title="QualiGlass AI",
    page_icon="🔍",
    layout="wide"
)

if "last_analyzed_image" not in st.session_state:
    st.session_state.last_analyzed_image = None

# Titre
st.title("QualiGlass AI")
st.write("Système intelligent de détection des défauts sur les bouteilles en verre.")

# État de l'API
st.subheader("État de l'API")

st.error("API non disponible — En attente du démarrage du serveur.")


# Importation d'une image
st.subheader("Importer une image")

image = st.file_uploader(
    "Choisissez une image de bouteille",
    type=["jpg", "jpeg", "png"],
    accept_multiple_files=False
)

# Afficher l'image importée
if image is not None:
    st.success("Image importée avec succès !")

    st.image(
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
    if image_hash == st.session_state.last_analyzed_image:

        st.warning("Cette image a déjà été analysée.")
        st.info("Veuillez importer une image différente.")

    else:
        if st.button("Analyser l'image"):

            st.session_state.last_analyzed_image = image_hash

            st.success("Image acceptée pour l'analyse.")
            st.info("L'analyse sera disponible lorsque l'API sera développée.")



# Zone des résultats
st.divider()
st.subheader("Résultats de l'analyse")

if image is not None:
    st.caption("Les résultats apparaîtront ici après la connexion à l'API.")
else:
    st.warning("Veuillez importer une image pour commencer.")
