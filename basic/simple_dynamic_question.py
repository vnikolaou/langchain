"""Prompt the user for a question and answer it with a LangChain OpenAI model."""

import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
import openai

load_dotenv()

os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY")

try:
  openai_llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)

  messages = [
    SystemMessage(content="You are a helpful assistant. Just answer the question directly without suggestions or other unnecessary information."),
    HumanMessage(content=input("Ask a question: "))
  ]
  response = openai_llm.invoke(messages)

  print(response.content)
except openai.RateLimitError:
  print("Rate limit exceeded. Please try again later.")
# print("OPEN_API_KEY:", os.environ.get("OPEN_API_KEY"))
