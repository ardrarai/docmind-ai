import fitz
import re

class PDFProcessor:
    def __init__(self, chunk_size=500, overlap=100):
        self.chunk_size = chunk_size
        self.overlap = overlap

    def clean_text(self, text):
        text = re.sub(r'(\w)-\s+(\w)', r'\1\2', text)
        text = re.sub(r'([a-z])([A-Z])', r'\1 \2', text)
        text = re.sub(r'([.,!?])([A-Za-z])', r'\1 \2', text)
        text = text.replace("ﬁ", "fi").replace("ﬂ", "fl")
        text = re.sub(r'\[\d+\]', '', text)
        text = re.sub(r'\s+', ' ', text)
        return text.strip()

    def extract_text(self, file):
        text = ""
        pdf = fitz.open(stream=file.read(), filetype="pdf")

        for page in pdf:
            text += page.get_text()

        return self.clean_text(text)

    def split_sentences(self, text):
        sentences = re.split(r'(?<=[.!?])\s+', text)
        return [s.strip() for s in sentences if len(s.strip()) > 20]

    def chunk_text(self, text):
        sentences = self.split_sentences(text)

        chunks = []
        current = ""

        for sentence in sentences:
            if len(current) + len(sentence) <= self.chunk_size:
                current += " " + sentence
            else:
                chunks.append(current.strip())
                current = current[-self.overlap:] + " " + sentence

        if current:
            chunks.append(current.strip())

        # remove garbage
        chunks = [c for c in chunks if len(c) > 80]

        return chunks[:40]
