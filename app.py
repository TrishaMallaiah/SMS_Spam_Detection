from flask import Flask, render_template, request
from src.predict import predict_message

app = Flask(__name__)

@app.route("/", methods=["GET", "POST"])
def home():

    result = None
    message = ""

    if request.method == "POST":
        message = request.form.get("message", "").strip()

        if message:
            result = predict_message(message)

    return render_template(
        "index.html",
        result=result,
        message=message
    )

if __name__ == "__main__":
    app.run(debug=True)
