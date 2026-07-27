from typing import TypedDict

from langgraph.graph import StateGraph

from llm import language_model
from vector_store import vector_store


class ChatState(TypedDict):
    question: str
    retrieved_chunks: list
    answer: str
    confidence: float


def retrieve_documents(state: ChatState):

    search_results = vector_store.similarity_search_with_score(
        query=state["question"],
        k=4,
    )

    retrieved_chunks = []
    similarity_scores = []

    for document, score in search_results:
        retrieved_chunks.append(document)
        similarity_scores.append(score)

    state["retrieved_chunks"] = retrieved_chunks

    if similarity_scores:
        state["confidence"] = round(float(similarity_scores[0]), 3)
    else:
        state["confidence"] = 0.0

    return state


def generate_answer(state: ChatState):

    context = "\n\n".join(
        document.page_content
        for document in state["retrieved_chunks"]
    )

    prompt = f"""
You are an AI assistant.

Answer ONLY using the provided context.

Do not use Markdown formatting.

Do not use bullet points (*, -, •).

Respond in plain text using complete sentences and short paragraphs.

If the answer is not present in the context, reply exactly:

"I couldn't find that information in the provided document."

Context:
{context}

Question:
{state["question"]}
"""

    response = language_model.invoke(prompt)

    # Robustly extract text from the model response
    answer = ""

    if hasattr(response, "text"):

        if callable(response.text):
            answer = response.text()
        else:
            answer = response.text

    elif hasattr(response, "content"):

        content = response.content

        if isinstance(content, str):
            answer = content

        elif isinstance(content, list):

            for item in content:

                if hasattr(item, "text"):

                    text = item.text
                    answer += text() if callable(text) else text

                elif isinstance(item, dict):

                    answer += item.get("text", "")

                else:

                    answer += str(item)

        else:

            answer = str(content)

    else:

        answer = str(response)

    answer = str(answer).strip()

    state["answer"] = answer

    return state


graph_builder = StateGraph(ChatState)

graph_builder.add_node(
    "retrieve_documents",
    retrieve_documents,
)

graph_builder.add_node(
    "generate_answer",
    generate_answer,
)

graph_builder.set_entry_point(
    "retrieve_documents"
)

graph_builder.add_edge(
    "retrieve_documents",
    "generate_answer",
)

graph_builder.set_finish_point(
    "generate_answer"
)

rag_graph = graph_builder.compile()