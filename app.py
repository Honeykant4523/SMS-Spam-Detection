
import streamlit as st
import pickle
from nltk.stem import PorterStemmer

st.set_page_config(page_title="MessageIQ", layout="wide")

# Styling
st.markdown("""
<style>
.stApp { background-color: #F4F6F1; color: #182536; }
h1, h2, h3, p { color: #182536; }
[data-testid="stHeaderActionElements"] { display: none; }

.st-key-brand_header [data-testid="stVerticalBlock"] { gap: 8px !important; }
.st-key-brand_header [data-testid="stHeading"] { margin: 0 !important; }
.st-key-brand_header [data-testid="stCaptionContainer"] { margin: 0 0 0 8px !important; }
.st-key-main_heading { margin-top: -18px !important; }

.stTextArea textarea {
    background-color: #F0F3ED;
    color: #182536;
    border: 1px solid #D9E3D8;
}
.stButton button {
    background-color: white;
    color: #407B63;
    border: 1px solid #D9E3D8;
}
.stButton button:hover { border-color: #407B63; color: #407B63; }
.stButton button[kind="primary"] {
    background-color: #407B63 !important;
    border-color: #407B63 !important;
}
.stButton button[kind="primary"] p { color: white !important; }
.stButton button[kind="primary"]:hover { background-color: #32654F !important; }
</style>
""", unsafe_allow_html=True)

# Load model and vectorizer
@st.cache_resource
def load_models():
    with open("models/model.pkl", "rb") as f:
        model = pickle.load(f)
    with open("models/vectorizer.pkl", "rb") as f:
        tfidf = pickle.load(f)
    return model, tfidf

model, tfidf = load_models()
stemmer = PorterStemmer()

# Clean message
def preprocess(text):
    return " ".join(stemmer.stem(word) for word in text.lower().split())

# Store result
if "result" not in st.session_state:
    st.session_state.result = None

# Select sample
def select_sample(message):
    st.session_state.message = message
    st.session_state.result = None

# Sample messages
samples = {
    "Prize Alert": "CONGRATULATIONS! You've been selected to WIN ₹50,000 CASH! Claim your FREE prize NOW! Limited offer! Click the link below to claim your reward immediately!",
    "Delivery Alert": "URGENT! Your parcel is blocked! Pay ₹25 immediately to release your package. You have won a FREE gift voucher too! Claim NOW before this offer expires! Click here to verify your details!",
    "Personal Chat": "Anushka, I have tea. Call me ASAP 👀😭",
    "Appointment Reminder": "Reminder: Your appointment is scheduled for tomorrow at 11 AM. Please let us know if you need to reschedule."
}

# Heading
with st.container(key="brand_header", gap=None):
    st.title(":material/filter_alt: MessageIQ")
    st.caption("THINK BEFORE YOU CLICK.")

with st.container(key="main_heading"):
    st.header("You won ₹50,000. Sure you did.")
    st.write("Big promises deserve a second opinion. Check that SMS before you trust it.")

left, right = st.columns([3, 2], gap="small")

# Message input
with left:
    with st.container(height=360, border=True):
        st.markdown("**Your Message**")
        st.text_area("SMS Message", key="message", height=75,
                     placeholder="Paste your SMS here...", label_visibility="collapsed")

        st.caption("Try a Sample")
        col1, col2 = st.columns(2, gap="small")

        with col1:
            st.button("Prize Alert", use_container_width=True,
                      on_click=select_sample, args=(samples["Prize Alert"],))
            st.button("Delivery Alert", use_container_width=True,
                      on_click=select_sample, args=(samples["Delivery Alert"],))

        with col2:
            st.button("Personal Chat", use_container_width=True,
                      on_click=select_sample, args=(samples["Personal Chat"],))
            st.button("Appointment Reminder", use_container_width=True,
                      on_click=select_sample, args=(samples["Appointment Reminder"],))

        check = st.button("Check That Text", type="primary", use_container_width=True)

# Prediction
if check:
    message = st.session_state.message

    if message.strip() == "":
        st.session_state.result = "empty"
    else:
        try:
            cleaned = preprocess(message)
            vector = tfidf.transform([cleaned])
            prediction = model.predict(vector)[0]
            st.session_state.result = int(prediction)
        except Exception:
            st.session_state.result = "error"

# Message analysis
with right:
    with st.container(height=360, border=True):
        st.markdown("**Message Analysis**")

        result = st.session_state.result

        with st.container(height=285, border=False, vertical_alignment="center"):
            if result == 1:
                heading = "Potential Spam Detected"
                description = "Suspicious message detected. Do not click unknown links or share OTPs, passwords, or banking details. Verify the sender before responding."

            elif result == 0:
                heading = "No Spam Detected"
                description = "No common spam patterns detected. Exercise caution with unknown senders and verify unexpected requests."

            elif result is None:
                heading = "Ready when you are."
                description = "Your message analysis will appear here."

            elif result == "empty":
                st.warning("Please enter a message to analyze.")

            else:
                st.error("Unable to analyze the message. Please try again.")

            if result in (0, 1, None):
                st.markdown(f"**{heading}**", text_alignment="center")
                st.markdown(description, text_alignment="center")

# Footer
st.caption("MESSAGEIQ · THE SECOND OPINION YOUR SMS NEEDS", text_alignment="center")
