"""
app.py — Part III: The Application

Same building blocks as the reference notebook: MobileNetV2 (Keras,
include_top=False, pooling='avg') as the feature extractor, and
sklearn's NearestNeighbors with cosine distance as the search index.
The notebook fits NearestNeighbors directly on the feature matrix in
memory -- we do the same here, just cached so it only happens once per
session instead of on every rerun.

Run:
    streamlit run app.py
"""

import json
import os

import numpy as np
import streamlit as st
from PIL import Image
from sklearn.neighbors import NearestNeighbors

from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet import preprocess_input
from tensorflow.keras.utils import img_to_array

IMAGES_DIR = "Jewellery_Data"
EMB_DIR = "embeddings"
TOP_K = 25
# sklearn's cosine "distance" is 1 - cosine_similarity, so smaller = more
# similar. A distance above this is treated as "not actually a match" --
# same guard the spec asks for (don't return confident-looking nonsense
# if someone uploads a photo of a phone).
DISTANCE_THRESHOLD = 0.55


# ---------------------------------------------------------------------------
# Cached resources -- loaded once per session, exactly like @st.cache_resource
# is meant to be used (the spec's Part III step 1 calls this out explicitly:
# skip it and the app crashes or crawls).
# ---------------------------------------------------------------------------

@st.cache_resource
def load_model():
    backbone = MobileNetV2(weights="imagenet", include_top=False, pooling="avg")
    backbone.trainable = False
    return backbone


@st.cache_resource
def load_index():
    embeddings = np.load(os.path.join(EMB_DIR, "embeddings.npy"))
    with open(os.path.join(EMB_DIR, "filenames.json")) as f:
        filenames = json.load(f)

    neighbors = NearestNeighbors(n_neighbors=min(TOP_K, len(filenames)), algorithm="brute", metric="cosine")
    neighbors.fit(embeddings)
    return neighbors, filenames


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

def embed_uploaded_image(pil_img: Image.Image, model, target_size=(224, 224)) -> np.ndarray:
    pil_img = pil_img.convert("RGB").resize(target_size)
    img_array = img_to_array(pil_img)
    preprocessed = preprocess_input(img_array)
    batch = np.expand_dims(preprocessed, axis=0)
    embedding = model.predict(batch, verbose=0).flatten()
    return embedding


def search(query_embedding: np.ndarray, neighbors: NearestNeighbors, filenames, k: int = TOP_K):
    distances, indices = neighbors.kneighbors([query_embedding], n_neighbors=min(k, len(filenames)))
    return [(filenames[idx], float(dist)) for dist, idx in zip(distances[0], indices[0])]


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------

def main():
    st.set_page_config(page_title="Jewelry Visual Search", layout="wide")
    st.title("Jewelry Visual Search Engine")
    st.caption("Upload a photo of a ring or necklace to find visually similar catalog items.")

    if not os.path.exists(os.path.join(EMB_DIR, "embeddings.npy")):
        st.error("No embeddings found. Run `embed()` from prepare_data.py first to index your catalog.")
        st.stop()

    model = load_model()
    neighbors, filenames = load_index()

    col_upload, col_results = st.columns([1, 2])

    with col_upload:
        st.subheader("Query image")
        source = st.radio("Image source", ["Upload", "Camera"], horizontal=True)
        query_file = (
            st.file_uploader("Upload a photo", type=["jpg", "jpeg", "png", "webp"])
            if source == "Upload"
            else st.camera_input("Take a photo")
        )
        if query_file is not None:
            query_img = Image.open(query_file)
            st.image(query_img, caption="Your query", use_container_width=True)

    with col_results:
        st.subheader("Matches")
        if query_file is None:
            st.info("Upload or capture an image to search the catalog.")
            return

        with st.spinner("Searching catalog..."):
            query_embedding = embed_uploaded_image(query_img, model)
            results = search(query_embedding, neighbors, filenames, k=TOP_K)

        # Keep only matches under the distance threshold -- this is the
        # "set a threshold if nothing similar" requirement from the spec.
        good_results = [(fn, dist) for fn, dist in results if dist <= DISTANCE_THRESHOLD]

        if not good_results:
            st.warning("No sufficiently similar items found in the catalog. Try a clearer photo of a ring or necklace.")
            return

        st.caption(f"Showing {len(good_results)} of {TOP_K} candidates under distance {DISTANCE_THRESHOLD}")

        n_cols = 5
        rows = [good_results[i:i + n_cols] for i in range(0, len(good_results), n_cols)]
        for row in rows:
            cols = st.columns(n_cols)
            for col, (fn, dist) in zip(cols, row):
                img_path = os.path.join(IMAGES_DIR, fn)
                with col:
                    if os.path.exists(img_path):
                        st.image(img_path, use_container_width=True)
                    st.caption(f"{fn}\ndist: {dist:.3f}")


if __name__ == "__main__":
    main()
