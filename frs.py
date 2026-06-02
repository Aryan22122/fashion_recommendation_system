import os
import pickle
import numpy as np
from numpy.linalg import norm
from PIL import Image
import streamlit as st
import tensorflow as tf
from keras.preprocessing import image
from tensorflow.keras.layers import GlobalMaxPooling2D
from keras.applications.resnet50 import ResNet50, preprocess_input
from sklearn.neighbors import NearestNeighbors
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


st.set_page_config(
    page_title="Fashion Recommendation System ",
    page_icon="",
    layout="wide"
)


st.markdown("""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;600;700&display=swap');

        html, body, [class*="css"]  {
            font-family: 'Poppins', sans-serif;
            color: #ffffff;
            background: linear-gradient(120deg, #FF9A9E, #FAD0C4, #FBC2EB, #A6C1EE);
            background-size: 400% 400%;
            animation: gradientBG 10s ease infinite;
        }

        @keyframes gradientBG {
            0% {background-position: 0% 50%;}
            50% {background-position: 100% 50%;}
            100% {background-position: 0% 50%;}
        }

        h1 {
            text-align: center;
            color: #ffffff;
            text-shadow: 2px 2px 12px rgba(255,255,255,0.8);
            animation: glow 2s ease-in-out infinite alternate;
        }

        @keyframes glow {
            from { text-shadow: 0 0 10px #fff, 0 0 20px #FF61D2, 0 0 30px #FF61D2; }
            to { text-shadow: 0 0 20px #fff, 0 0 40px #FE6B8B, 0 0 60px #FE6B8B; }
        }

        .stTextInput>div>div>input {
            background-color: rgba(255,255,255,0.9);
            color: #333;
            border-radius: 12px;
            border: 2px solid #FE6B8B;
            padding: 10px;
            font-weight: 500;
        }

        .stButton>button {
            background: linear-gradient(90deg, #FF61D2, #FE9090, #FEE140);
            color: white;
            font-weight: bold;
            border: none;
            border-radius: 20px;
            padding: 12px 25px;
            transition: all 0.3s ease;
            box-shadow: 0px 4px 10px rgba(0,0,0,0.3);
        }

        .stButton>button:hover {
            background: linear-gradient(90deg, #FEE140, #FA709A, #FEE140);
            transform: scale(1.05);
            box-shadow: 0px 8px 20px rgba(255, 255, 255, 0.6);
        }

        .block-container {
            background: rgba(255,255,255,0.15);
            border-radius: 15px;
            padding: 20px;
            backdrop-filter: blur(12px);
            border: 1px solid rgba(255,255,255,0.4);
        }

        .stImage>img {
            border-radius: 15px;
            box-shadow: 0 5px 15px rgba(255, 255, 255, 0.4);
            transition: transform 0.3s ease;
        }

        .stImage>img:hover {
            transform: scale(1.08);
        }

        .stFileUploader>div>div>button {
            background: linear-gradient(90deg, #A1FFCE, #FAFFD1);
            color: #333;
            border-radius: 12px;
            font-weight: bold;
        }

        .stAlert {
            background: rgba(255,255,255,0.3);
            color: #222;
            font-weight: 500;
            border-radius: 10px;
        }

        hr {
            border: 1px solid #FFF;
            opacity: 0.4;
        }
    </style>
""", unsafe_allow_html=True)


model_text = SentenceTransformer('all-MiniLM-L6-v2')

if "df" not in st.session_state:
    st.session_state.df = None
if "start" not in st.session_state:
    st.session_state.start = 0
if "end" not in st.session_state:
    st.session_state.end = 5


col1, spacer, col2 = st.columns([1, 0.05, 1])


with col1:
    st.markdown("<h1> Text-Based Fashion Finder</h1>", unsafe_allow_html=True)
    st.markdown("<p style='text-align:center;'>Search trendy outfits by name or style </p>", unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        if st.button("Male Collection"):
            with open("df_embedding_men.pkl", "rb") as f:
                st.session_state.df = pickle.load(f)
            st.session_state.start = 0
            st.session_state.end = 5
            st.success("Loaded  Male Fashion Data!")

    with c2:
        if st.button("Female Collection"):
            with open("df_embedding_women.pkl", "rb") as f:
                st.session_state.df = pickle.load(f)
            st.session_state.start = 0
            st.session_state.end = 5
            st.success("Loaded  Female Fashion Data!")

    user_input = st.text_input("Describe your look:", placeholder="e.g., red evening gown, blue ripped jeans...")

    if user_input and st.session_state.df:
        sent = user_input.lower().replace("-", " ")
        sent = " ".join(sent.split())

        sent_embedding = model_text.encode(sent, convert_to_numpy=True).reshape(1, -1)

        similarity_scores = {}
        for key, val_embedding in st.session_state.df.items():
            sim = cosine_similarity(val_embedding.reshape(1, -1), sent_embedding)[0][0]
            similarity_scores[key] = sim

        topk_idx = sorted(similarity_scores, key=similarity_scores.get, reverse=True)
        print(topk_idx)
        images_folder = r"C:\Users\ARYAN SHARMA\Desktop\images"

        st.markdown("---")
        st.subheader("Your Style Matches")

        cols = st.columns(5)
        for i, key in enumerate(topk_idx[st.session_state.start:st.session_state.end]):
            image_path = os.path.join(images_folder, f"{key}.jpg")
            if os.path.exists(image_path):
                with cols[i % 5]:
                    st.image(image_path, use_container_width=True)

        if st.session_state.end < len(topk_idx):
            if st.button("Show More Styles"):
                st.session_state.start += 5
                st.session_state.end += 5


with spacer:
    st.markdown("<div style='border-left: 3px dashed white; height: 100vh;'></div>", unsafe_allow_html=True)


with col2:
    import streamlit as st
    import numpy as np
    import pickle
    import os
    from PIL import Image
    from numpy.linalg import norm

    import tensorflow as tf
    from keras.applications.resnet50 import ResNet50, preprocess_input
    from keras.preprocessing import image
    from tensorflow.keras.layers import GlobalMaxPooling2D
    from sklearn.neighbors import NearestNeighbors

    # -------------------- UI / CSS --------------------
    st.markdown("<h1 style='text-align:center;'>📸 Image-Based Recommender</h1>", unsafe_allow_html=True)
    st.markdown("<p style='text-align:center;'>Upload an outfit image to discover similar looks</p>",
                unsafe_allow_html=True)
    st.markdown("---")


    # -------------------- LOAD DATA --------------------
    @st.cache_resource
    def load_embeddings():
        feature_list = np.array(pickle.load(open("image_embeddings.pkl", "rb")))
        filenames = pickle.load(open("image_filenames.pkl", "rb"))

        feature_list = feature_list / norm(feature_list, axis=1, keepdims=True)
        return feature_list, filenames


    feature_list, filenames = load_embeddings()


    # -------------------- MODEL --------------------
    @st.cache_resource
    def load_model():
        base_model = ResNet50(
            weights="imagenet",
            include_top=False,
            input_shape=(224, 224, 3)
        )
        base_model.trainable = False
        model = tf.keras.Sequential([
            base_model,
            GlobalMaxPooling2D()
        ])
        return model


    model = load_model()


    # -------------------- KNN --------------------
    @st.cache_resource
    def load_neighbors(features):
        nn = NearestNeighbors(n_neighbors=6, algorithm="brute", metric="euclidean")
        nn.fit(features)
        return nn


    neighbors = load_neighbors(feature_list)

    # -------------------- IMAGE UPLOAD --------------------
    uploaded_image = st.file_uploader(
        "Upload a clothing image",
        type=["jpg", "jpeg", "png"]
    )

    # -------------------- PROCESS --------------------
    if uploaded_image is not None:
        st.image(uploaded_image, caption="Query Image", width=250)

        img = Image.open(uploaded_image).convert("RGB").resize((224, 224))
        img_array = image.img_to_array(img)
        expanded_img_array = np.expand_dims(img_array, axis=0)
        preprocessed_img = preprocess_input(expanded_img_array)

        query_features = model.predict(preprocessed_img).flatten()
        query_features = query_features / norm(query_features)

        distances, indices = neighbors.kneighbors([query_features])

        # Skip first index (query image itself)
        recommended_indices = indices[0][1:6]
        print(recommended_indices)

        st.subheader("Top 5 Similar Styles")
        cols = st.columns(5)

        for i, idx in enumerate(recommended_indices):
            img_name = os.path.basename(filenames[idx])
            img_path = os.path.join(images_folder, img_name)

            if os.path.exists(img_path):
                with cols[i]:
                    st.image(img_path, use_container_width=True)



