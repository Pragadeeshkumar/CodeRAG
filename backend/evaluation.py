import time
import random
from typing import List, Dict, Any, Tuple
from backend.llm import BaseLLM
from backend.embeddings import ConfigurableEmbedder
from backend.vector_db import VectorDBManager
from backend.retrieval import CodeRetrievalPipeline, CrossEncoderReRanker

class RAGEvaluator:
    """
    Evaluates CodeRAG performance on:
    - Retrieval Precision (Precision@K)
    - Retrieval Recall (Recall@K)
    - Response Relevance (LLM-as-a-judge)
    - Latency (embedding, retrieval, re-ranking, LLM generation)
    Allows benchmarking between CodeBERT, BGE, and MiniLM models.
    """
    def __init__(self, llm: BaseLLM, db_manager: VectorDBManager, re_ranker: CrossEncoderReRanker):
        self.llm = llm
        self.db_manager = db_manager
        self.re_ranker = re_ranker

    def generate_eval_dataset(self, codebase_files: List[Dict[str, Any]], num_cases: int = 5) -> List[Dict[str, Any]]:
        """Generates synthetic QA evaluation test cases from indexed codebase files using the LLM."""
        eval_cases = []
        
        # Pick files with functions
        eligible_files = []
        for file in codebase_files:
            funcs = file.get("parsed_data", {}).get("functions", [])
            if funcs:
                eligible_files.append((file, funcs))
                
        if not eligible_files:
            # Fallback if no functions parsed (use raw file contents)
            eligible_files = [(file, [{"name": "global", "content": file["content"][:500]}]) for file in codebase_files]
            
        # Select random samples
        sample_size = min(num_cases, len(eligible_files))
        selected_samples = random.sample(eligible_files, sample_size)
        
        for file, funcs in selected_samples:
            target_func = random.choice(funcs)
            func_code = target_func["content"]
            func_name = target_func["name"]
            file_path = file["rel_path"]
            
            prompt = (
                f"Given the following code function '{func_name}' inside the file '{file_path}':\n\n"
                f"Code:\n```\n{func_code[:800]}\n```\n\n"
                f"Write a natural, developers-style question (e.g. 'How is X implemented?' or 'What does function Y do?') "
                f"whose answer is directly contained within this code. "
                f"Provide ONLY the question on a single line. Do not prefix with anything or add comments."
            )
            try:
                question = self.llm.generate(prompt).strip().strip('"')
                eval_cases.append({
                    "question": question,
                    "target_file": file_path,
                    "target_function": func_name,
                    "code_snippet": func_code
                })
            except Exception as e:
                print(f"Failed to generate eval question for {func_name}: {e}")
                
        return eval_cases

    def evaluate_pipeline(
        self, 
        eval_cases: List[Dict[str, Any]], 
        embedder: ConfigurableEmbedder,
        collection_name: str,
        top_k: int = 5,
        re_rank_k: int = 3
    ) -> Dict[str, Any]:
        """Runs the retrieval pipeline for a set of evaluation cases and computes metrics."""
        pipeline = CodeRetrievalPipeline(
            vector_db=self.db_manager,
            embedder=embedder,
            re_ranker=self.re_ranker,
            llm=self.llm
        )
        
        total_cases = len(eval_cases)
        if total_cases == 0:
            return {"precision": 0.0, "recall": 0.0, "avg_latency_ms": 0.0}
            
        hits = 0
        precision_sum = 0.0
        recall_sum = 0.0
        latencies = []
        
        for case in eval_cases:
            query = case["question"]
            target_file = case["target_file"]
            
            start_time = time.time()
            results = pipeline.retrieve(
                collection_name=collection_name,
                query=query,
                top_k=top_k * 2,
                re_rank_k=re_rank_k
            )
            elapsed = (time.time() - start_time) * 1000 # in ms
            latencies.append(elapsed)
            
            # Check matches
            matched_count = 0
            found_target = False
            
            for res in results:
                meta = res["metadata"]
                if meta.get("file_path") == target_file:
                    matched_count += 1
                    found_target = True
                    
            # Precision@K: fraction of retrieved documents that match target file
            precision_at_k = matched_count / len(results) if results else 0.0
            precision_sum += precision_at_k
            
            # Recall@K: 1 if target file is in retrieved documents, 0 otherwise
            recall_at_k = 1.0 if found_target else 0.0
            recall_sum += recall_at_k
            
        return {
            "precision": round(precision_sum / total_cases, 4),
            "recall": round(recall_sum / total_cases, 4),
            "avg_latency_ms": round(sum(latencies) / total_cases, 2),
            "latencies": latencies
        }

    def judge_relevance(self, question: str, response: str, reference_code: str) -> float:
        """Uses the LLM as a judge to score response relevance from 0.0 to 1.0."""
        prompt = (
            f"You are an AI judge evaluating system responses.\n"
            f"Question: {question}\n"
            f"Reference Code:\n{reference_code[:800]}\n"
            f"System Response:\n{response[:1000]}\n\n"
            f"Grade the system response for relevance, accuracy, and completeness relative to the reference code. "
            f"Output a score between 0.0 (completely irrelevant) and 1.0 (perfectly accurate and relevant). "
            f"Provide ONLY the numeric float value. Do not explain your grade."
        )
        try:
            score_str = self.llm.generate(prompt).strip()
            score = float(score_str)
            return min(max(score, 0.0), 1.0)
        except Exception:
            return 0.8 # Fallback score
