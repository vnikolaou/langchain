"""
Generate a PNG image with OpenAI, create a filename title from that image,
and save it locally using a LangChain runnable pipeline.

This is a learning/example script, not a production-ready service:
- No retry policy for API or filesystem failures.
- No input validation or prompt-length limits.
- No token, request, or image-cost measurement.
- No exception handling or cleanup for partial failures.
- No secure filename uniqueness; random names are only for this example.
- No validation of output structure; it might be used in donwntrem pipelines that expect a specific format.
"""

import base64
import os
import random
import string

from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from openai import OpenAI


def show_available_models(client):
    """Print image-related model IDs available to the configured account."""
    models = client.models.list()

    for model in sorted(models.data, key=lambda m: m.id):
        if "image" in model.id or "dall-e" in model.id:
            print(model.id)


def random_alphanumeric(length=10):
    """Generate a short random name for the example image filename."""
    characters = string.ascii_letters + string.digits
    return "".join(random.choice(characters) for _ in range(length))


def create_image(client, prompt):
    """Generate a Base64 PNG and return only the image data."""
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
    """Use a vision model to create a filename title and return image metadata."""
    title_response = client.responses.create(
        model="gpt-4.1-mini",
        input=[{
            # LangChain supports SystemMessage/HumanMessage, but this Responses API call uses OpenAI's plain message dictionary format with role and content.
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

    # Return both values because the first version expected title and image data.
    # This pipeline uses only the title at the assignment stage.
    return title, image_base64


def save_image(image_base64):
    """Decode a Base64 PNG and save it under a random filename."""
    image_bytes = base64.b64decode(image_base64)

    filename = f"images/{random_alphanumeric()}.png"

    with open(filename, "wb") as f:
        f.write(image_bytes)

    return filename


load_dotenv()

# Build the OpenAI client from OPENAI_API_KEY in the environment.
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# Wrap the Python functions as runnables. Each runnable that uses the dictionary
# reads only the key it needs; it does not replace the whole dictionary.
creator = RunnableLambda(lambda data: create_image(client, data["prompt"]))
labeler = RunnableLambda(lambda data: label_image(client, data["image"])[0])
saver = RunnableLambda(lambda data: save_image(data["image"]))

# The pipeline below deliberately preserves the shared dictionary throughout.
# RunnablePassthrough.assign() adds a key without discarding existing keys.
# This is useful for auditing or debugging because the original prompt and every
# intermediate result remain available until the final stage.
chain = (
    # Convert the plain input into the audit dictionary's first key.
    RunnableLambda(lambda prompt: {"prompt": prompt})

    # Receive {prompt}; add the Base64 image while preserving prompt.
    | RunnablePassthrough.assign(
        image=creator,
    )

    # Receive {prompt, image}; add title while preserving both existing keys.
    | RunnablePassthrough.assign(
        title=labeler,
    )

    # Receive {prompt, image, title}; save the image and record its filename.
    | RunnablePassthrough.assign(
        filename=saver,
    )

    # Remove the large transient image value before returning the audit result.
    | RunnableLambda(
        lambda data: {
            "prompt": data["prompt"],
            "title": data["title"],
            "filename": data["filename"],
        }
    )
)

# Ask once for the image topic. The plain string is converted into a dictionary
# in the first pipeline stage so the remaining stages can add and retain data.
prompt = input("Create an image based on this topic: ")

# Invoke with the plain prompt; the pipeline builds and reduces the dictionary.
response = chain.invoke(prompt)

print(response)

