from flask import Flask, render_template, request
import joblib

app = Flask(__name__)

# Load trained model and vectorizer
model = joblib.load("sentiment_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")


@app.route("/", methods=["GET", "POST"])
def home():

    prediction = None

    if request.method == "POST":

        text = request.form["text"]

        if text.strip():

            text_vector = vectorizer.transform([text])

            result = model.predict(text_vector)[0]

            confidence = model.predict_proba(text_vector)[0].max()

            if result == 1:
                label = "POSITIVE"
                emoji = "😊"
            else:
                label = "NEGATIVE"
                emoji = "😞"

            prediction = {
                "label": label,
                "emoji": emoji,
                "score": round(confidence * 100, 2)
            }

    return render_template("index.html", prediction=prediction)


if __name__ == "__main__":
    app.run(debug=True)