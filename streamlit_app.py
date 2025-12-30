import pickle as pkl
import streamlit as st
import re
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

model = pkl.load(open("nlp_model.pkl","rb"))

stopwords = set(stopwords.words('english'))
PS = PorterStemmer()
tfid = pkl.load(open("tfid_vectorizer.pkl","rb"))

def unwanted(text):

    text = re.sub(r'http\S',"",text)

    text = re.sub(r'[^a-z\s]',"",text)

    return text

def custom(text):

    text = text.lower()
    text = unwanted(text)
    text = " ".join([PS.stem(i) for i in word_tokenize(text) if i not in stopwords])
    result = tfid.transform([text])
    new_result = model.predict(result)
    return "Positive" if new_result == 1 else "Negative"


st.set_page_config(page_title='IMDB Movie Ratings Sentiment Analysis',layout='centered')
st.title('IMDB Movie Ratings Sentiment Analysis')

st.image("imbd.png", width=150)

text = st.text_area("Enter movie review text:", height=200)

if st.button("Analyze Sentiment"):
    if text.strip():
        sentiment = custom(text)
        st.write(sentiment)
    else:
        st.write("Please enter some text to analyze.")

