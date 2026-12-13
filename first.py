from sentence_transformers import SentenceTransformer
from huggingface_hub import login
from dotenv import get_key
from google import genai

DOTENV_PATH = ".env"
HUGGINGFACE_API_KEY = get_key(DOTENV_PATH, "HUGGINGFACE_API_TOKEN")
GEMINI_API_KEY = get_key(DOTENV_PATH, "GEMINI_API_TOKEN")

login(HUGGINGFACE_API_KEY)

# 1. Load local embedding model
embed_model = SentenceTransformer("BILGEM-AI/Bilge-embedding-1B", trust_remote_code=True)

documents = [
    "Siparişiniz kargoya verildikten sonra 1-3 iş günü içinde teslim edilir.",
    "Hasarlı gelen ürünleri 14 gün içinde ücretsiz iade edebilirsiniz.",
    "Koltuk takımlarımız 2 yıl garanti kapsamındadır."
]

query = "Aldığım ürün kırık çıktı, geri gönderebilir miyim?"

# Generate embeddings
doc_embeddings = embed_model.encode(documents)
query_embedding = embed_model.encode(query)

# 2. Retrieve the most relevant document
similarities = embed_model.similarity(query_embedding, doc_embeddings)[0]
best_idx = similarities.argmax().item()
best_score = similarities[best_idx].item()
retrieved_doc = documents[best_idx]

print(f"Matched Document (Score: {best_score:.4f}): {retrieved_doc}\n")

# 3. Generate response with Gemini API
client = genai.Client(api_key=GEMINI_API_KEY)

prompt = f"""Sen bir müşteri destek asistanısın.
Sadece aşağıdaki bilgiye dayanarak müşterinin sorusunu kısa ve kibar bir şekilde yanıtla.
Bilgi dışında bir şey uydurma.

Bilgi: {retrieved_doc}
Müşteri Sorusu: {query}"""

response = client.models.generate_content(
    model="gemini-3.5-flash-lite",
    contents=prompt,
)

print("Gemini Response:")
print(response.text)