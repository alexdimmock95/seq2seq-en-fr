import streamlit as st
from inference import translate

st.title("English → French Translator")
text = st.text_area("Enter English text")
if st.button("Translate") and text.strip():
    try:
        st.write(translate(text))
    except OSError:
        st.error("Train the model first or place the saved model in runs/default/final.")
