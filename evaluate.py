from sentence_transformers import SentenceTransformer, util
import language_tool_python

# 1️⃣ Expected topic or model answer (judge reference)
expected_answer = """
Artificial intelligence is revolutionizing education by enabling personalized learning, automating evaluations, and improving accessibility.
"""

# 2️⃣ Transcribed speech (output from Whisper)
spoken_text = """
Artificial intelligence is transforming education by helping teachers and students learn efficiently.
"""

# 3️⃣ Initialize models
model = SentenceTransformer('all-MiniLM-L6-v2')
tool = language_tool_python.LanguageTool('en-US')

# --- CONTENT SIMILARITY ---
emb1 = model.encode(expected_answer, convert_to_tensor=True)
emb2 = model.encode(spoken_text, convert_to_tensor=True)
similarity = util.cos_sim(emb1, emb2).item() * 100  # 0-100%

# --- GRAMMAR CHECK ---
matches = tool.check(spoken_text)
grammar_errors = len(matches)
grammar_score = max(0, 100 - grammar_errors * 2)

# --- FINAL SCORE (Weighted) ---
final_score = (similarity * 0.6) + (grammar_score * 0.4)

print("\n--- AI Judge Evaluation ---")
print(f"Content Similarity : {similarity:.2f}%")
print(f"Grammar Score      : {grammar_score:.2f}%")
print(f"Final Evaluation   : {final_score:.2f}/100")
