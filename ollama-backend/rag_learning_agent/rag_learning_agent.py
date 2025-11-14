"""
RAG Learning Agent (single-file prototype)

Features:
- Builds/loads a FAISS index for customer + transaction text chunks
- Flask API with endpoints:
  - POST /ask  -> {query: str} returns answer, context, and query_id
  - POST /feedback -> {query_id: int, helpful: 0|1, note: optional}
  - POST /add_csv -> form-data file uploads to add new CSV rows (customers.csv, transactions.csv)
  - POST /reindex -> rebuild full index from current CSVs
  - GET  /memory -> list recent stored interactions
- Persistent storage:
  - index/faiss.index    (FAISS binary)
  - index/passages.jsonl (passage metadata)
  - memory.sqlite       (SQLite DB for query logs + feedback)
- Incremental updates: /add_csv will append new passages and add embeddings to existing index
- Ollama call: attempts local Ollama HTTP API (http://localhost:11434/api/generate)
  If unavailable, returns a fallback response built from prompt.

Requirements:
pip install flask pandas sentence-transformers faiss-cpu requests tqdm

Run:
python3 rag_learning_agent.py
"""

import os
import json
import time
import sqlite3
import threading
from pathlib import Path
from flask import Flask, request, jsonify
from sentence_transformers import SentenceTransformer
import numpy as np
import faiss
import pandas as pd
import requests
from tqdm import tqdm

# ---------------------- Configuration ----------------------
DATA_DIR = Path('.') / 'data'
INDEX_DIR = Path('index')
INDEX_DIR.mkdir(exist_ok=True)
PASSAGES_FILE = INDEX_DIR / 'passages.jsonl'
FAISS_INDEX_FILE = INDEX_DIR / 'faiss.index'
EMBED_MODEL = 'all-MiniLM-L6-v2'
TOP_K = 5

OLLAMA_API = 'http://localhost:11434/api/generate'
OLLAMA_MODEL = 'inventory-chatbot:latest'

MEMORY_DB = Path('memory.sqlite')
LOCK = threading.Lock()

# ---------------------- Utilities ----------------------
def init_memory_db():
    conn = sqlite3.connect(str(MEMORY_DB))
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS queries (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            query TEXT,
            prompt TEXT,
            response TEXT,
            timestamp REAL
        )
    ''')
    c.execute('''
        CREATE TABLE IF NOT EXISTS feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            query_id INTEGER,
            helpful INTEGER,
            note TEXT,
            timestamp REAL
        )
    ''')
    conn.commit()
    conn.close()

def save_query_memory(query, prompt, response):
    conn = sqlite3.connect(str(MEMORY_DB))
    c = conn.cursor()
    c.execute('INSERT INTO queries (query, prompt, response, timestamp) VALUES (?, ?, ?, ?)',
              (query, prompt, response, time.time()))
    qid = c.lastrowid
    conn.commit()
    conn.close()
    return qid

def save_feedback(query_id, helpful, note=None):
    conn = sqlite3.connect(str(MEMORY_DB))
    c = conn.cursor()
    c.execute('INSERT INTO feedback (query_id, helpful, note, timestamp) VALUES (?, ?, ?, ?)',
              (query_id, helpful, note, time.time()))
    conn.commit()
    conn.close()

# ---------------------- Passage creation ----------------------
def load_csvs():
    cust_path = DATA_DIR / 'customers.csv'
    tx_path = DATA_DIR / 'transactions.csv'
    customers = pd.DataFrame()
    transactions = pd.DataFrame()
    if cust_path.exists():
        customers = pd.read_csv(cust_path)
    if tx_path.exists():
        transactions = pd.read_csv(tx_path)
    return customers, transactions

def make_customer_text(row):
    parts = [f"customer_id: {row.get('customer_id')}"]
    for col in ['first_name','last_name','email','phone','address','name']:
        if col in row and pd.notna(row[col]):
            parts.append(f"{col}: {row[col]}")
    return ' | '.join(parts)

def make_transaction_text(row):
    parts = [f"transaction_id: {row.get('transaction_id')}", f"customer_id: {row.get('customer_id')}"]
    for col in ['type','amount','date','description']:
        if col in row and pd.notna(row[col]):
            parts.append(f"{col}: {row[col]}")
    return ' | '.join(parts)

def build_passages_from_data(customers, transactions):
    passages = []
    for _, r in customers.iterrows():
        passages.append({'id': f"customer::{int(r['customer_id'])}", 'text': make_customer_text(r)})
    for _, r in transactions.iterrows():
        passages.append({'id': f"transaction::{int(r['transaction_id'])}", 'text': make_transaction_text(r)})
    return passages

# ---------------------- FAISS Index Wrapper ----------------------
class FaissIndexWrapper:
    def __init__(self, model_name=EMBED_MODEL):
        self.model = SentenceTransformer(model_name)
        self.index = None
        self.passages = []
        self.dim = None

    def exists(self):
        return FAISS_INDEX_FILE.exists() and PASSAGES_FILE.exists()

    def save(self):
        with LOCK:
            faiss.write_index(self.index, str(FAISS_INDEX_FILE))
            with open(PASSAGES_FILE, 'w', encoding='utf-8') as f:
                for p in self.passages:
                    f.write(json.dumps(p, ensure_ascii=False) + '\n')

    def load(self):
        with LOCK:
            self.index = faiss.read_index(str(FAISS_INDEX_FILE))
            self.passages = []
            with open(PASSAGES_FILE, 'r', encoding='utf-8') as f:
                for line in f:
                    self.passages.append(json.loads(line))
            if self.passages:
                emb = self.model.encode([self.passages[0]['text']])
                self.dim = emb.shape[1]

    def build(self, passages):
        print('Building FAISS index with', len(passages), 'passages...')
        self.passages = passages
        texts = [p['text'] for p in passages]
        embeddings = self.model.encode(texts, show_progress_bar=True, convert_to_numpy=True)
        self.dim = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(self.dim)
        faiss.normalize_L2(embeddings)
        self.index.add(embeddings.astype('float32'))
        self.save()
        print('Index built and saved.')

    def add_passages(self, new_passages):
        if not new_passages:
            return
        texts = [p['text'] for p in new_passages]
        embeddings = self.model.encode(texts, convert_to_numpy=True)
        faiss.normalize_L2(embeddings)
        with LOCK:
            if self.index is None:
                self.dim = embeddings.shape[1]
                self.index = faiss.IndexFlatIP(self.dim)
            self.index.add(embeddings.astype('float32'))
            self.passages.extend(new_passages)
            with open(PASSAGES_FILE, 'a', encoding='utf-8') as f:
                for p in new_passages:
                    f.write(json.dumps(p, ensure_ascii=False) + '\n')
            faiss.write_index(self.index, str(FAISS_INDEX_FILE))

    def search(self, query, top_k=TOP_K):
        qemb = self.model.encode([query], convert_to_numpy=True)
        faiss.normalize_L2(qemb)
        with LOCK:
            if self.index is None:
                raise RuntimeError('Index not ready')
            D, I = self.index.search(np.array(qemb, dtype='float32'), top_k)
        results = []
        for score, idx in zip(D[0], I[0]):
            if idx < 0 or idx >= len(self.passages):
                continue
            p = self.passages[idx].copy()
            p['score'] = float(score)
            results.append(p)
        return results

# ---------------------- Ollama Integration ----------------------
def call_ollama_chat(prompt):
    payload = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False
    }
    try:
        r = requests.post(OLLAMA_API, json=payload, timeout=15)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        return {'error': str(e)}

# ---------------------- Flask App ----------------------
app = Flask(__name__)
INDEX = FaissIndexWrapper()
init_memory_db()

# load existing index if available
if INDEX.exists():
    try:
        INDEX.load()
        print('Loaded existing FAISS index with', len(INDEX.passages), 'passages')
    except Exception as e:
        print('Failed to load index:', e)

@app.route('/ask', methods=['POST'])
def ask():
    data = request.get_json(force=True)
    query = data.get('query')
    top_k = int(data.get('top_k', TOP_K))
    if not query:
        return jsonify({'error': 'query required'}), 400

    try:
        hits = INDEX.search(query, top_k=top_k)
    except Exception as e:
        return jsonify({'error': 'index not ready', 'details': str(e)}), 500

    context = '\n\n'.join([f"[{h['id']}] {h['text']}" for h in hits])
    prompt = f"You are a helpful financial assistant. Use the following context to answer the question.\n\nCONTEXT:\n{context}\n\nQUESTION: {query}\n\nIf the context does not contain the answer, say you don't know. Cite relevant passage ids in your answer."

    ollama_resp = call_ollama_chat(prompt)
    if 'error' in ollama_resp:
        answer_text = 'OLLAMA_NOT_AVAILABLE: ' + str(ollama_resp['error']) + '\n\nFALLBACK_PROMPT:\n' + prompt
        resp_obj = {'answer': answer_text, 'context': hits}
    else:
        answer_text = ollama_resp.get('response', '')
        resp_obj = {'answer': answer_text, 'context': hits}

    qid = save_query_memory(query, prompt, resp_obj['answer'])
    resp_obj['query_id'] = qid
    return jsonify(resp_obj)

@app.route('/feedback', methods=['POST'])
def feedback():
    data = request.get_json(force=True)
    qid = data.get('query_id')
    helpful = int(data.get('helpful', 0))
    note = data.get('note')
    if not qid:
        return jsonify({'error': 'query_id required'}), 400
    save_feedback(qid, helpful, note)
    return jsonify({'ok': True})

@app.route('/add_csv', methods=['POST'])
def add_csv():
    uploaded_files = request.files
    new_passages = []
    if 'customers' in uploaded_files:
        cust = pd.read_csv(uploaded_files['customers'])
        for _, r in cust.iterrows():
            new_passages.append({'id': f"customer::{int(r['customer_id'])}", 'text': make_customer_text(r)})
    if 'transactions' in uploaded_files:
        tx = pd.read_csv(uploaded_files['transactions'])
        for _, r in tx.iterrows():
            new_passages.append({'id': f"transaction::{int(r['transaction_id'])}", 'text': make_transaction_text(r)})
    if not new_passages:
        return jsonify({'error': 'no files or no rows found'}), 400
    INDEX.add_passages(new_passages)
    return jsonify({'added': len(new_passages)})

@app.route('/reindex', methods=['POST'])
def reindex():
    customers, transactions = load_csvs()
    passages = build_passages_from_data(customers, transactions)
    INDEX.build(passages)
    return jsonify({'ok': True, 'count': len(passages)})

@app.route('/memory', methods=['GET'])
def memory():
    conn = sqlite3.connect(str(MEMORY_DB))
    c = conn.cursor()
    c.execute('SELECT id, query, response, timestamp FROM queries ORDER BY timestamp DESC LIMIT 50')
    rows = c.fetchall()
    conn.close()
    out = [{'id': r[0], 'query': r[1], 'response': r[2], 'timestamp': r[3]} for r in rows]
    return jsonify(out)

if __name__ == '__main__':
    if not INDEX.exists():
        customers, transactions = load_csvs()
        passages = build_passages_from_data(customers, transactions)
        if passages:
            INDEX.build(passages)
    print('Starting RAG learning agent on http://127.0.0.1:5000')
    app.run(host='127.0.0.1', port=5000)
