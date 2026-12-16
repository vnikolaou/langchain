"""
Generate a PNG image with OpenAI, create a filename title from that image,
and save it locally using a LangChain runnable pipeline.
"""

import base64
import os

from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda
from openai import OpenAI


def show_available_models(client):
    # Fetch the models available to the configured OpenAI account/project.
    models = client.models.list()

    # Sort model IDs alphabetically and display image-related models only.
    for model in sorted(models.data, key=lambda m: m.id):
        if "image" in model.id or "dall-e" in model.id:
            print(model.id)


# Ask once for the topic; the resulting string is passed directly through the chain.
prompt = input("Create an image based on this topic: ")


def create_image(client, prompt):
    # Request a Base64 PNG from the OpenAI Images API.
    raw_image = client.images.generate(
        model="gpt-image-2.6-sunburst",
        prompt=prompt,
        size="1024x1024",
        quality="medium",
        output_format="png",  # Options: png, jpeg, or webp
        n=1,
    )

    # The chain passes this Base64 string to the image-labeling runnable next.
    image_base64 = raw_image.data[0].b64_json
    return image_base64


def label_image(client, image_base64):
    # Send the generated image to a vision-capable model for a filename title.
    title_response = client.responses.create(
        model="gpt-4.1-mini",
        input=[{
            "role": "user",
            "content": [
                {
                    "type": "input_text",
                    "text": (
                        "Give me a brief filename title for this image. "
                        "Return only lowercase words separated by hyphens."
                    ),
                },
                {
                    "type": "input_image",
                    "image_url": "data:image/png;base64," + image_base64,
                },
            ],
        }],
    )

    title = title_response.output_text.strip()

    # Return both values because the saver needs the title and the image data.
    return title, image_base64


def save_image(title, image_base64):
    # Decode Base64 text back into binary PNG data.
    image_bytes = base64.b64decode(image_base64)

    # Save the PNG and report the filename to the user.
    with open(f"{title}.png", "wb") as f:
        f.write(image_bytes)

    return f"Saved image as {title}.png"


load_dotenv()

# Build the OpenAI client from OPENAI_API_KEY in the environment.
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# Wrap each Python function as a runnable that accepts one chain input.
creator = RunnableLambda(lambda image_prompt: create_image(client, image_prompt))
labeler = RunnableLambda(lambda base64_image: label_image(client, base64_image))

# Unpack (title, image_base64) from label_image and pass both values to save_image.
saver = RunnableLambda(lambda result: save_image(*result))

# Compose the stages: create, label, save, then convert final output to a string.
chain = creator | labeler | saver | StrOutputParser()

# Invoke the chain with the plain prompt string; no prompt template or dictionary is needed.
response = chain.invoke(prompt)

print(response)

