import os 
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
#from langchain_core.messages import SystemMessage, HumanMessage mantık için yaptık
from langchain_core.prompts import ChatPromptTemplate

# .env dosyasını yükle
load_dotenv()
google_api_key = os.getenv("GOOGLE_API_KEY")

if not google_api_key:
    print("API key is not found")

model = ChatGoogleGenerativeAI(
    model = "gemini-3.5-flash-lite"
)
#dışarıdan bilgi enjekte etmek için dosya gibi mi ? 
prompt = ChatPromptTemplate(
    [
        ("system", "Sen teknik konuları anlatan eğitim asistanısın"),
        ("human", 
         """Konu: {topic}"""),
    ]

)
message = prompt.format_messages(topic="Büyük dil modelleri nedir, bir cümle ile cevap ver?")

# promptu gönder
response = model.invoke(message)

print(response.content)

# Proje yapısı mil_std document.py
#create_vector_db.py
#rag.py
