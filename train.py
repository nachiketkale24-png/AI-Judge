import whisper

# Load model
model = whisper.load_model("tiny")

# Transcribe the audio
result = model.transcribe("data/sample1.wav")

# Print output clearly
print("\n--- Transcription Result ---")
print(result["text"])
