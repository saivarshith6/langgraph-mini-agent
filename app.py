from typing import TypedDict
from langgraph.graph import StateGraph, END
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

load_dotenv()

# LLM
llm = ChatGoogleGenerativeAI(
    model="gemini-1.5-flash",
    temperature=0
)

# State
class AgentState(TypedDict):
    question: str
    research: str
    answer: str


# Node 1: Research Agent
def research_node(state: AgentState):

    question = state["question"]

    prompt = f"""
    You are a research assistant.

    Give short research notes about:
    {question}
    """

    response = llm.invoke(prompt)

    return {
        "research": response.content
    }


# Node 2: Answer Agent
def answer_node(state: AgentState):

    question = state["question"]
    research = state["research"]

    prompt = f"""
    Question:
    {question}

    Research Notes:
    {research}

    Generate a clear final answer.
    """

    response = llm.invoke(prompt)

    return {
        "answer": response.content
    }


# Build Graph
builder = StateGraph(AgentState)

builder.add_node("research_node", research_node)
builder.add_node("answer_node", answer_node)

builder.set_entry_point("research_node")

builder.add_edge("research_node", "answer_node")
builder.add_edge("answer_node", END)

graph = builder.compile()


# Run App
if __name__ == "__main__":

    user_question = input("Ask something: ")

    result = graph.invoke({
        "question": user_question
    })

    print("\n--- Research ---\n")
    print(result["research"])

    print("\n--- Final Answer ---\n")
    print(result["answer"])