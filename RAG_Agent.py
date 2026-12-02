
import re
from dotenv import load_dotenv
from typing import Annotated, TypedDict

from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.graph import START, END, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

# 1. Initialize environment and models
load_dotenv()

llm = ChatOpenAI(
    model="gpt-4o",
    temperature=0
)
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

# 2. Load PDF, split it into chunks, and create vector database
pdf = PyPDFLoader("synthetic_patient_medical_records.pdf")
pages = pdf.load()

# Extract patient IDs and add them to page metadata
for page in pages:
    match = re.search(r"DEMO-\d{3}", page.page_content)

    if match:
        page.metadata["patient_id"] = match.group()


splitter = RecursiveCharacterTextSplitter(
    chunk_size=700,
    chunk_overlap=100
)
chunks = splitter.split_documents(pages)

vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="./medical_db",
    collection_name="patient_records"
)

retriever = vectorstore.as_retriever(search_kwargs={"k": 1})

# 3. Create retrieval tool
@tool
def retrieve_documents(query: str) -> str:
    """Retrieve relevant patient medical records from the knowledge base."""

    docs = retriever.invoke(query)

    if not docs:
        return "No relevant patient information found in the medical records."

    # Format retrieved chunks with their source pages
    results = []

    for doc in docs:
        page = doc.metadata.get("page", 0) + 1
        patient_id = doc.metadata.get("patient_id", "Unknown")

        results.append(
            f"Patient ID: {patient_id}\n"
            f"Source: Page {page}\n"
            f"Medical Record:\n{doc.page_content}"
        )

    return "\n\n---\n\n".join(results)

tools = [retrieve_documents]
llm = llm.bind_tools(tools)

# 4. Define LangGraph state and workflow
class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

system_prompt = system_prompt = """
You are an AI medical records assistant.

Your task is to answer questions using the patient medical records
available in the knowledge base.

INSTRUCTIONS:

1. RETRIEVAL
- Use retrieve_documents to find relevant medical information.
- Retrieve information before answering questions about patients.
- You may call the retrieval tool multiple times if necessary.

2. ANSWER GENERATION
- Generate a clear, natural-language answer.
- Summarize the retrieved information instead of copying entire document chunks.
- Answer the user's specific question directly.
- Include the patient ID whenever discussing a patient.
- Use bullet points when presenting multiple medical details.

3. ACCURACY
- Only use information found in the retrieved documents.
- Never invent patient information, diagnoses, medications, or test results.
- If information is unavailable, explicitly state that it is not documented.
- Clearly distinguish between different patients.
- Do not make assumptions based on incomplete information.

4. SOURCES
- Include the source PDF page number for each patient's information.
- Use citations in the format: [Source: Page X].

5. MEDICAL SAFETY
- Provide factual summaries of documented medical information.
- Do not independently diagnose conditions or prescribe treatments.
- Remind users that medical decisions should be made by qualified
  healthcare professionals.

Your goal is to provide accurate, concise, and well-structured
answers grounded in the retrieved patient records.
"""

def call_llm(state: AgentState):
    """Generate an answer using the LLM and conversation history."""

    messages = [
        SystemMessage(content=system_prompt)
    ] + state["messages"]

    response = llm.invoke(messages)

    return {"messages": [response]}


def route(state: AgentState):
    """Route to retrieval when the LLM requests a tool call."""

    last_message = state["messages"][-1]

    if last_message.tool_calls:
        return "retrieve"

    return END


# Build the graph: LLM -> Retrieval -> LLM
graph = StateGraph(AgentState)

graph.add_node("llm", call_llm)
graph.add_node("retrieve", ToolNode(tools))

graph.add_edge(START, "llm")
graph.add_conditional_edges("llm", route)
graph.add_edge("retrieve", "llm")

agent = graph.compile()

# 5. Interactive chat
def run_agent():
    print("=== RAG Agent ===")

    queries = [
        "Which patient has chronic kidney disease?",
        "Which patient has type 2 diabetes?",

    ]

    for query in queries:
        print ("=============================================")
        print(f"\nQuestion: {query}")

        result = agent.invoke({
            "messages": [HumanMessage(content=query)]
        })

        print("\n========== FINAL ANSWER ==========")
        print(result["messages"][-1].content)

if __name__ == "__main__":
    run_agent()
