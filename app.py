from flask import Flask, request, jsonify, render_template

from rag_graph import rag_graph

app = Flask(__name__)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/chat", methods=["POST"])
def chat():

    question = request.json["question"]

    result = rag_graph.invoke(
        {
            "question": question
        }
    )

    context = []

    for document in result["retrieved_chunks"]:

        context.append(
            {
                "page": document.metadata.get("page", "Unknown"),
                "text": document.page_content,
            }
        )

    return jsonify(
        {
            "answer": result["answer"],
            "confidence": round(float(result["confidence"]), 3),
            "context": context,
        }
    )


if __name__ == "__main__":
    app.run(debug=True)