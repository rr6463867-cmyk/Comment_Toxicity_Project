import streamlit as st
import tensorflow as tf
import pickle
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Load model
model = tf.keras.models.load_model("toxicity_model.keras")

# Load tokenizer
with open("tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

labels = [
    "Toxic",
    "Severe Toxic",
    "Obscene",
    "Threat",
    "Insult",
    "Identity Hate"
]

st.title("Comment Toxicity Detection")

comment = st.text_area("Enter a comment")

if st.button("Predict"):
    seq = tokenizer.texts_to_sequences([comment])
    padded = pad_sequences(seq, maxlen=150)
    prediction = model.predict(padded)[0]

    st.subheader("Prediction Scores")

    toxic = False
    for label, score in zip(labels, prediction):
        st.write(f"{label}: {score:.4f}")
        if score > 0.5:
            toxic = True

    if toxic:
        st.error("Toxic Comment Detected")
    else:
        st.success("Non-Toxic Comment")
