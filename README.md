# Jewelry Visual Search Engine

A visual similarity search tool for jewelry: upload a photo of a ring or necklace, and it finds visually similar items from a catalog, no text search, no tags, just image-to-image matching.

## How it works
Every catalog image is passed through MobileNetV2 (pretrained on ImageNet, classification head removed) to produce a 1280-dimensional embedding, a numerical "fingerprint" of what the image looks like.
These embeddings are precomputed once and stored, so search stays fast.
When a user uploads a photo, it gets embedded the same way, then compared against every catalog embedding using cosine similarity.
The closest matches are shown, with a similarity threshold so an unrelated photo (e.g. not a jewelry item) returns no misleading results instead of a confident-looking wrong answer.
Stack
- MobileNetV2 (Keras/TensorFlow): feature extraction via transfer learning
- scikit-learn NearestNeighbors: cosine similarity search
- Streamlit: the web interface
- Trained/searched on the Tanishq Jewellery Dataset (rings & necklaces)

https://visualsearching.streamlit.app/
