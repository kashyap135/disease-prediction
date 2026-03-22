import streamlit as st
import pandas as pd
import numpy as np
import joblib

# ----------------------------
# Load models and preprocessing tools
# ----------------------------
lr_model = joblib.load("logistic_model.pkl")
knn_model = joblib.load("knn_model.pkl")
scaler = joblib.load("scaler.pkl")
le = joblib.load("label_encoder.pkl")

# Load dataset (your cleaned one)
df = pd.read_csv(r"C:/Users/kashy/Desktop/aidd/filtered_symptom_disease_dataset (3).csv", encoding="utf-8")
selected_symptoms = list(df.columns[:-1])  # all except 'diseases'

# ----------------------------
# Streamlit UI setup
# ----------------------------
st.set_page_config(page_title="AI Symptom Chatbot", page_icon="🩺")
st.title("🩺 AI Health Assistant")
st.markdown("💬 Let's find out what might be going on — just type your symptoms like a conversation.")

# Keep chat history
if "messages" not in st.session_state:
    st.session_state.messages = []
if "symptoms_list" not in st.session_state:
    st.session_state.symptoms_list = []
if "suggested" not in st.session_state:
    st.session_state.suggested = []

# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# ----------------------------
# Helper: Get symptoms list for a disease
# ----------------------------
def get_symptoms_for(disease):
    row = df[df["diseases"] == disease]
    if not row.empty:
        return list(row.drop(columns=["diseases"]).iloc[0][row.iloc[0] == 1].index)
    return []

# ----------------------------
# Chat input
# ----------------------------
user_input = st.chat_input("Type your symptoms (e.g., fever, headache, chills):")

if user_input:
    # --- Store user message ---
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)
        # --- Exit phrases ---
    done_words = ["done", "i'm fine", "im fine", "no more", "thank you", "thats it", "that’s it", "fine now"]

    if any(phrase in user_input.lower() for phrase in done_words):
        if st.session_state.symptoms_list:
            # Final prediction based on all collected symptoms
            input_vector = [1 if s in st.session_state.symptoms_list else 0 for s in selected_symptoms]
            input_df = pd.DataFrame([input_vector], columns=selected_symptoms)
            input_scaled = scaler.transform(input_df)

            lr_pred = lr_model.predict_proba(input_scaled)[0]
            knn_pred = knn_model.predict_proba(input_scaled)[0]
            final_probs = (lr_pred + knn_pred) / 2
            sorted_indices = np.argsort(final_probs)[::-1]
            top_disease = le.inverse_transform([sorted_indices[0]])[0]

            final_msg = f"✅ Based on everything you told me, the most likely condition is **{top_disease}**.\n\n" \
                        f"🩻 Please consult a medical professional for confirmation."
        else:
            final_msg = "You didn’t mention any symptoms yet. Please describe a few before finishing."

        st.session_state.messages.append({"role": "assistant", "content": final_msg})
        with st.chat_message("assistant"):
            st.markdown(final_msg)

        st.stop()  # ✅ stops further execution of Streamlit app for this run

    # --- Process user input ---
    user_symptoms = [s.strip().lower() for s in user_input.split(",") if s.strip()]

    # 🔹 CLEANUP common phrases
    clean_phrases = ["i have", "i am having", "i feel", "i’m having", "feeling of", "having", "suffering from"]
    for i in range(len(user_symptoms)):
        for phrase in clean_phrases:
            user_symptoms[i] = user_symptoms[i].replace(phrase, "").strip()

    # --- Identify valid & invalid symptoms ---
    valid_symptoms = [s for s in user_symptoms if s in selected_symptoms]
    invalid_symptoms = [s for s in user_symptoms if s not in selected_symptoms]

    # If no valid symptoms
    if not valid_symptoms:
        warn = f"😅 I didn’t recognize these: {', '.join(invalid_symptoms)}.\n\n" \
               f"Here’s a list of valid symptoms you can use:\n\n" + ", ".join(selected_symptoms[:30]) + "..."
        st.session_state.messages.append({"role": "assistant", "content": warn})
        with st.chat_message("assistant"):
            st.markdown(warn)
    else:
        # Add valid symptoms
        st.session_state.symptoms_list.extend(valid_symptoms)
        st.session_state.symptoms_list = list(set(st.session_state.symptoms_list))  # avoid duplicates

        # --- Predict disease ---
        input_vector = [1 if s in st.session_state.symptoms_list else 0 for s in selected_symptoms]
        input_df = pd.DataFrame([input_vector], columns=selected_symptoms)
        input_scaled = scaler.transform(input_df)

        # Combine both model probabilities
        lr_pred = lr_model.predict_proba(input_scaled)[0]
        knn_pred = knn_model.predict_proba(input_scaled)[0]
        final_probs = (lr_pred + knn_pred) / 2
        sorted_indices = np.argsort(final_probs)[::-1]
        top1 = le.inverse_transform([sorted_indices[0]])[0]
        top2 = le.inverse_transform([sorted_indices[1]])[0]

        # --- Chatbot reply with prediction ---
        reply = f"🩺 I think it could be **{top1}**, or maybe **{top2}**."
        st.session_state.messages.append({"role": "assistant", "content": reply})
        with st.chat_message("assistant"):
            st.markdown(reply)

        # --- Suggest further symptoms ---
        s1 = set(get_symptoms_for(top1))
        s2 = set(get_symptoms_for(top2))
        suggested = list((s1 | s2) - set(st.session_state.symptoms_list))
        suggested = [s for s in suggested if s in selected_symptoms][:6]
        st.session_state.suggested = suggested

        if suggested:
            suggestion_msg = (
                "🤔 You might also have some of these symptoms: " + ", ".join(suggested) +
                "\nIf yes, type them below to refine my diagnosis."
            )
            st.session_state.messages.append({"role": "assistant", "content": suggestion_msg})
            with st.chat_message("assistant"):
                st.markdown(suggestion_msg)

# ----------------------------
# If user already gave symptoms and added new ones
# ----------------------------
elif st.session_state.suggested:
    st.chat_message("assistant").markdown("💡 You can type additional symptoms to refine my prediction.")
# ----------------------------
# Start Over button (in case user wants fresh session)
# ----------------------------
st.markdown("---")
if st.button("🔄 Start Over"):
    st.session_state.clear()
    st.rerun()