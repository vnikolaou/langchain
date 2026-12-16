"""Generate short explanations with a local TinyLlama Hugging Face model through LangChain."""

import time

from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_core.output_parsers import StrOutputParser

def call_llm(llm, prompt, max_retries=2):
    retries = 0
    while retries <= max_retries:
        try:
            return llm.invoke(prompt)
        except RuntimeError as e:
            print(f"Unexpected error calling model: {e}")
            print(f"Waiting and retrying ({retries+1}/{max_retries+1})")
            time.sleep(2) # Give system time to free resources
            retries += 1
    return "Model is currently not available. Please try again later."

llm = HuggingFacePipeline.from_model_id(
    model_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    task="text-generation",
    # Greedy decoding makes text generation more deterministic by always choosing the highest-probability next token. (do_sample=False)
    pipeline_kwargs=dict( 
       max_new_tokens=512,
       do_sample=False,
       # Slightly penalize previously generated tokens to reduce repetition in the response.
       repetition_penalty=1.03,
    ),
)

chat_model = ChatHuggingFace(llm=llm)

prompt = PromptTemplate.from_template("Explain the {subject} in 3 lines maximum.")

# RunnableLambda adapts the custom retry function into a LangChain runnable for use in the chain.
retryable_llm = RunnableLambda(lambda subject: call_llm(chat_model, prompt.format(subject=subject)))

chain = prompt | retryable_llm

response = chain.invoke({"subject": input("Enter a subject to explain in 3 lines: ")})

print(response.content)

