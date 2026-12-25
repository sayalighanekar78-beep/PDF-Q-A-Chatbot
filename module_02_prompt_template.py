from dotenv import load_dotenv
from langchain_groq import ChatGroq

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
load_dotenv()

llm = ChatGroq(
    model = 'openai/gpt-oss-120b',
    temperature =0.7,
)

prompt = ChatPromptTemplate.from_messages([
    ("system", """You are a senior research analyst with 20 years of experience. Your job is to provide clear, concise, and accurate information.  STRICT RULES: 1. Retrun ONLY the answer without any preamble or introduction. 2. Do NOT start with "Sure","Of Course","Great question" etc.  3.Be direct and factual . 4.Use bullet points when listing multiple items, 5.keep the response under 100 words. """),
    ( "human", "explain the following topic: {topic}")
    
])

chain = prompt | llm | StrOutputParser()

response = chain.invoke({"topic": "What is prompt engineering?"})
print(response)
