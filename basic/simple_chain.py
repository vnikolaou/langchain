"""Demonstrate a simple LangChain chat chain that answers a Python factorial question."""

import os
from dotenv import load_dotenv
from langchain_openai import OpenAI, ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
import openai
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY")

try:
  prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant. Just answer the question directly without suggestions or other unnecessary information."),
    ("human", "{question}")
  ])

  # Use this model for a low-reasoning-effort chat response in the prompt chain.
  chat = ChatOpenAI(model="gpt-6-luna", reasoning_effort="low")

  # StrOutputParser as it is here, returns the model's text directly, equivalent to response.content, as a plain string.
  chain = prompt | chat | StrOutputParser()
  
  response = chain.invoke({"question": "Give me a function in python that calculates a factorial product."})

  print(response)
except openai.RateLimitError:
  print("Rate limit exceeded. Please try again later.")
# print("OPEN_API_KEY:", os.environ.get("OPEN_API_KEY"))
