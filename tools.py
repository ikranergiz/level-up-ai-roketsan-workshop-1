import os 
from dotenv import load_dotenv
from langchain.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from rag import retriever, chain as rag_chain

load_dotenv()

genai_model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")
genai_prompt = ChatPromptTemplate.from_messages([("system", "Sen genel soruları cevaplayan bir ai asistanısın."),
                                                 ("human", "{question}")])

general_chain = genai_prompt | genai_model |StrOutputParser()
@tool
def general_question_tool(question: str) -> str:
    """
    Genel bilgi, günlük yaşam, yazılım sorularını cevaplamak için kullanılır.
    """
    response = general_chain.invoke({"question": question})
    return response


@tool
def mil_std_rag_tool(question: str) -> str:
    """
    MIL-STD (askeri standartlar) ile ilgili sorulara, doküman tabanlı arama (RAG)
    yaparak cevap vermek için kullanılır.
    """
    documents = retriever.invoke(question)
    context = "\n\n".join(document.page_content for document in documents)
    response = rag_chain.invoke({"context": context, "question": question})
    return response