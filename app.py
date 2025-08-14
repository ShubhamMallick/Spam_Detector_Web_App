import streamlit as st
import joblib
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# Page configuration
st.set_page_config(
    page_title="SMS Spam Shield",
    page_icon="📱",
    layout="centered",
)

# Custom CSS for styling
st.markdown("""
<style>
    /* Simple animations */
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(10px); }
        to { opacity: 1; transform: translateY(0); }
    }
    
    @keyframes pulse {
        0%, 100% { transform: scale(1); }
        50% { transform: scale(1.02); }
    }

    /* Button styling with high contrast */
    .stButton > button {
        background: linear-gradient(45deg, #007bff, #0056b3) !important;
        color: white !important;
        border: none !important;
        border-radius: 20px !important;
        padding: 12px 24px !important;
        font-weight: bold !important;
        font-size: 16px !important;
        transition: all 0.3s ease !important;
        width: 100% !important;
        margin: 10px 0 !important;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 8px 16px rgba(0, 123, 255, 0.3) !important;
        background: linear-gradient(45deg, #0056b3, #004085) !important;
    }

    /* Text area styling */
    .stTextArea > div > div > textarea {
        background-color: white !important;
        color: #333333 !important;
        border: 2px solid #007bff !important;
        border-radius: 10px !important;
        font-size: 16px !important;
    }

    /* Result cards with high contrast */
    .result-card {
        padding: 20px !important;
        border-radius: 15px !important;
        margin: 20px 0 !important;
        animation: fadeIn 0.5s ease-out !important;
        border: 2px solid !important;
    }
    
    .ham-result {
        background-color: #d4edda !important;
        border-color: #28a745 !important;
        color: #155724 !important;
    }
    
    .spam-result {
        background-color: #f8d7da !important;
        border-color: #dc3545 !important;
        color: #721c24 !important;
    }
    
    .confidence-text {
        font-size: 24px !important;
        font-weight: bold !important;
        margin: 10px 0 !important;
    }

    /* Title styling */
    .main-title {
        text-align: center !important;
        color: #333333 !important;
        font-size: 2.5rem !important;
        margin-bottom: 10px !important;
        animation: fadeIn 0.8s ease-out !important;
    }
    
    .subtitle {
        text-align: center !important;
        color: #666666 !important;
        font-size: 1.2rem !important;
        margin-bottom: 30px !important;
        animation: fadeIn 1s ease-out !important;
    }
</style>
""", unsafe_allow_html=True)

# Load resources
nltk.download('stopwords')
model = joblib.load('spam_model.pkl')
vectorizer = joblib.load('tfidf_vectorizer.pkl')

# Preprocessing function
def preprocess_text(text):
    stemmer = PorterStemmer()
    clean_text = re.sub('[^a-zA-Z]', ' ', text)
    clean_text = clean_text.lower()
    words = clean_text.split()
    words = [stemmer.stem(word) for word in words 
             if word not in stopwords.words('english')]
    return ' '.join(words)

# Simple state for quick-fill samples
if 'message_input' not in st.session_state:
    st.session_state.message_input = ''

# App layout
st.markdown('<div class="main">', unsafe_allow_html=True)

# Header
st.markdown('<h1 class="main-title">📱 SMS Spam Shield</h1>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Detect spam SMS in seconds using a trained ML model.</div>', unsafe_allow_html=True)

# How to use
with st.expander("How to use", expanded=True):
    st.markdown(
        """
        - Enter or paste an SMS message in the box below.
        - Click "Analyze Message" to classify it as Ham or Spam.
        - Check the confidence score to understand certainty.
        - Try the sample messages to see how it works.
        """
    )

# Sample messages quick-fill
with st.expander("Try sample messages"):
    c1, c2 = st.columns(2)
    with c1:
        st.caption("Ham examples")
        if st.button("📩 Meeting at 10am tomorrow"):
            st.session_state.message_input = "Don't forget our meeting tomorrow at 10 AM in conference room B."
        if st.button("📩 Send the report when free"):
            st.session_state.message_input = "Can you send me the report when you get a chance?"
    with c2:
        st.caption("Spam examples")
        if st.button("🚫 Claim your $1000 prize"):
            st.session_state.message_input = "Congratulations! You've won a $1000 gift card. Click here to claim: http://fakegift.com"
        if st.button("🚫 Urgent bank verification"):
            st.session_state.message_input = "URGENT: Your bank account has been compromised. Call 555-1234 immediately."

# Input area
message = st.text_area(
    "Enter your SMS message:",
    key="message_input",
    height=140,
    placeholder="Type or paste your SMS message here..."
)

# Classification button
if st.button("Analyze Message", type="primary"):
    msg = st.session_state.get("message_input", "")
    if msg.strip() == "":
        st.warning("Please enter a message before analyzing!", icon="⚠️")
    else:
        with st.spinner("Analyzing message..."):
            # Preprocess
            processed = preprocess_text(msg)
            # Vectorize
            vectorized = vectorizer.transform([processed])
            # Predict
            prediction = model.predict(vectorized)[0]
            probability = model.predict_proba(vectorized)[0].max()
            
            # Display results
            if prediction == 0:
                st.markdown(f"""
                    <div class="result-card ham-result">
                        <h3>✅ Legitimate Message (HAM)</h3>
                        <div class="confidence-text">Confidence: {probability:.2%}</div>
                        <p>This message appears to be safe and legitimate.</p>
                    </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                    <div class="result-card spam-result">
                        <h3>🚫 Spam Alert!</h3>
                        <div class="confidence-text">Confidence: {probability:.2%}</div>
                        <p>Warning: This message has characteristics of spam.</p>
                    </div>
                """, unsafe_allow_html=True)

# Footer
st.markdown("""
    <div class="footer">
        <p>Powered by Multinomial Naive Bayes | Accuracy: 97.8%</p>
    </div>
""", unsafe_allow_html=True)

st.markdown('</div>', unsafe_allow_html=True)