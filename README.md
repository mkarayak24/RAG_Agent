# Medical RAG Agent

A Retrieval-Augmented Generation (RAG) demo that answers questions about **synthetic patient medical records**. 
It uses LangChain to load and process PDF records, ChromaDB to retrieve relevant chunks, OpenAI models for embeddings and answer generation, and LangGraph to orchestrate the agent workflow.

> **Disclaimer:** This project uses fictional demonstration data only. It is not a medical device and must not be used for diagnosis, treatment, or clinical decisions. Do not upload real patient records without appropriate authorization, privacy safeguards, and compliant infrastructure.

## Architecture

```text
Synthetic patient PDF
        |
        v
    PyPDFLoader
        |
        v
 Patient ID metadata
        |
        v
 Recursive text splitting
        |
        v
 OpenAI embeddings
        |
        v
     ChromaDB
        |
        v
    User question
        |
        v
   LangGraph agent
        |
        v
 Retrieval tool (if needed)
        |
        v
 Retrieved chunks + page IDs
        |
        v
      OpenAI LLM
        |
        v
 Grounded natural-language answer
```
