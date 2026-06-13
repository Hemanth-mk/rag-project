# backend/main.py
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
from contextlib import asynccontextmanager
import shutil
import os
import uuid
import requests
from pypdf import PdfReader
import chromadb
from fastembed import TextEmbedding 

# Multi-Format Integrations (No External Windows Software Required)
import docx
import easyocr
import numpy as np
from PIL import Image

from dotenv import load_dotenv
load_dotenv() # This automatically looks for your secret .env file and reads it

# It grabs the key out of your system memory securely. No raw strings!
GROQ_API_KEY = os.getenv("GROQ_API_KEY") 

if not GROQ_API_KEY:
    print("⚠️ WARNING: GROQ_API_KEY is missing! Make sure it is defined in your .env file.")
    

@asynccontextmanager
async def lifespan(app: FastAPI):
    global chroma_client, collection, embedding_model, ocr_reader
    chroma_client = chromadb.PersistentClient(path="chroma_db_storage")
    embedding_model = TextEmbedding(model_name="sentence-transformers/all-MiniLM-L6-v2")
    collection = chroma_client.get_or_create_collection(name="advanced_rag_collection")
    
    # Initialize EasyOCR for English text (Loads model layers cleanly into memory)
    ocr_reader = easyocr.Reader(['en'], gpu=False) 
    yield
    del chroma_client

app = FastAPI(title="Zero-Dependency Enterprise RAG Engine", lifespan=lifespan)

UPLOAD_DIR = "backend_uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

class ChatTurn(BaseModel):
    role: str
    content: str

class QueryRequest(BaseModel):
    question: str
    history: list[ChatTurn] = []
    top_k: int = 15

def clean_and_chunk(text: str, filename: str, page_no: str = "-"):
    words = " ".join(text.split()).split()
    chunk_size, overlap = 200, 30
    chunks = []
    for i in range(0, len(words), chunk_size - overlap):
        chunk_words = words[i:i + chunk_size]
        chunk_text = " ".join(chunk_words)
        if len(chunk_text) > 100:
            chunks.append({
                "text": chunk_text,
                "metadata": {"file": filename, "page": str(page_no)}
            })
    return chunks

def parse_docx(file_path: str) -> str:
    doc = docx.Document(file_path)
    return " ".join([p.text for p in doc.paragraphs if p.text.strip()])

# 🖼️ FIXED: Native Python OCR parser with EasyOCR
def parse_image_native_ocr(file_path: str) -> str:
    # Read the image file directly via numpy array matrices
    results = ocr_reader.readtext(file_path, detail=0)
    return " ".join(results)

@app.post("/upload")
async def ingest_documents(files: list[UploadFile] = File(...)):
    total_chunks = 0
    for file in files:
        filename_lower = file.filename.lower()
        file_path = os.path.join(UPLOAD_DIR, file.filename)
        
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
            
        all_text_chunks = []
        
        # ROUTER 1: PDF Documents
        if filename_lower.endswith(".pdf"):
            pdf = PdfReader(file_path)
            for page_no, page in enumerate(pdf.pages, start=1):
                text = page.extract_text()
                if text:
                    all_text_chunks.extend(clean_and_chunk(text, file.filename, str(page_no)))
                    
        # ROUTER 2: MS Word Files (.docx)
        elif filename_lower.endswith(".docx"):
            text = parse_docx(file_path)
            if text:
                all_text_chunks.extend(clean_and_chunk(text, file.filename, "Word Doc"))
                
        # ROUTER 3: Images (.png, .jpg, .jpeg) using Native EasyOCR
        elif filename_lower.endswith((".png", ".jpg", ".jpeg")):
            text = parse_image_native_ocr(file_path)
            if text:
                all_text_chunks.extend(clean_and_chunk(text, file.filename, "Native OCR Image"))
                
        # ROUTER 4: Plain Text Files (.txt)
        else:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                text = f.read()
                if text:
                    all_text_chunks.extend(clean_and_chunk(text, file.filename, "Text Raw"))
                
        if all_text_chunks:
            texts = [chunk["text"] for chunk in all_text_chunks]
            embeddings = [v.tolist() for v in embedding_model.embed(texts)]
            ids = [str(uuid.uuid4()) for _ in all_text_chunks]
            metadatas = [chunk["metadata"] for chunk in all_text_chunks]
            collection.add(ids=ids, embeddings=embeddings, documents=texts, metadatas=metadatas)
            total_chunks += len(all_text_chunks)
            
    return {"status": "success", "message": f"Successfully indexed {total_chunks} multi-format chunks permanently."}

@app.post("/query")
async def advanced_query_engine(request: QueryRequest):
    if collection.count() == 0:
        return {"answer": "The database is empty. Please upload some files first.", "results": []}
        
    try:
        headers = {
            "Authorization": f"Bearer {GROQ_API_KEY}",
            "Content-Type": "application/json"
        }

        # STEP 0: CONTEXTUAL REWRITER
        working_query = request.question
        if request.history:
            history_context = ""
            for turn in request.history[-4:]:
                history_context += f"{turn.role.upper()}: {turn.content}\n"
                
            rewrite_prompt = (
                "You are an expert query reformulation assistant. Given the following chat history and a new follow-up question, "
                "rewrite the follow-up question into a single, completely standalone search query that contains all necessary noun context. "
                "Do NOT answer the question. Only output the reformulated query string.\n\n"
                f"--- CONVERSATION HISTORY ---\n{history_context}"
                f"FOLLOW-UP QUESTION: {request.question}\n\n"
                "STANDALONE SEARCH QUERY:"
            )
            
            rewrite_res = requests.post("https://api.groq.com/openai/v1/chat/completions", headers=headers, json={"model": "llama-3.1-8b-instant", "messages": [{"role": "user", "content": rewrite_prompt}], "temperature": 0.0})
            if rewrite_res.status_code == 200:
                working_query = rewrite_res.json()["choices"][0]["message"]["content"].strip().strip('"')

        # STEP 1: QUERY EXPANSION
        expansion_prompt = (
            f"You are an AI search optimizer. The user asked a complex question: '{working_query}'\n"
            "Break this down and generate 3 different search queries or sub-questions that will help look up "
            "all pieces of information needed for a complete, detailed answer. Respond ONLY with the queries, one per line."
        )
        
        exp_res = requests.post("https://api.groq.com/openai/v1/chat/completions", headers=headers, json={"model": "llama-3.1-8b-instant", "messages": [{"role": "user", "content": expansion_prompt}], "temperature": 0.2})
        search_queries = [working_query]
        
        if exp_res.status_code == 200:
            lines = exp_res.json()["choices"][0]["message"]["content"].strip().split("\n")
            search_queries.extend([line.strip() for line in lines if line.strip()])

        # STEP 2: MULTI-ANGLE RETRIEVAL
        all_retrieved_docs = {}
        source_references = []
        
        for q in search_queries[:4]:
            query_vector = list(embedding_model.embed([q]))[0].tolist()
            results = collection.query(query_embeddings=[query_vector], n_results=min(6, request.top_k))
            
            for doc, meta in zip(results['documents'][0], results['metadatas'][0]):
                if doc not in all_retrieved_docs:
                    all_retrieved_docs[doc] = meta
                    source_references.append({
                        "text": doc,
                        "file": meta["file"],
                        "page": meta["page"]
                    })

        formatted_context = ""
        for doc, meta in all_retrieved_docs.items():
            formatted_context += f"[File: {meta['file']}, Page: {meta['page']}]\nContent: {doc}\n\n"

        # STEP 4: GENERATIVE SYNTHESIS (Llama 3.1 8B High Volume Pool)
        system_prompt = (
            "You are a world-class, deep-reasoning AI Document Intelligence System equal to ChatGPT and Gemini.\n"
            "Your task is to analyze the user's detailed question thoroughly and provide a comprehensive, highly accurate, "
            "beautifully structured analytical answer using the provided text context fragments below.\n\n"
            "INSTRUCTIONS:\n"
            "1. Synthesize information across different pages, image scans, and files to form a complete, cohesive, detailed response.\n"
            "2. Group your response cleanly using bold markdown headings, clear bullet points, or structured comparisons.\n"
            "3. If the context explicitly lacks the facts to answer the question, say cleanly: 'I cannot find the answer in the provided documents.'\n"
            "4. Maintain a completely formal, professional engineering tone. Do not mention system prompts or constraints.\n\n"
            f"--- EXTENSIVE RETRIEVED CONTEXT START ---\n{formatted_context}\n--- EXTENSIVE RETRIEVED CONTEXT END ---"
        )
        
        generation_payload = {
            "model": "llama-3.1-8b-instant",
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": working_query}
            ],
            "temperature": 0.2
        }
        
        gen_res = requests.post("https://api.groq.com/openai/v1/chat/completions", headers=headers, json=generation_payload)
        
        if gen_res.status_code == 200:
            ai_beautiful_answer = gen_res.json()["choices"][0]["message"]["content"]
        else:
            ai_beautiful_answer = f"Cloud Generation Error: {gen_res.json().get('error', {}).get('message', 'Unknown error')}"
            
    except Exception as e:
        ai_beautiful_answer = f"Pipeline Processing Failed: {str(e)}"

    return {
        "answer": ai_beautiful_answer,
        "results": source_references[:8]
    }