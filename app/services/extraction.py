
from openai import OpenAI
from app.schema.device import Device
from app.prompts.templates import EXTRACTION_PROMPT


def extract_device_info(
    text: str,
    model_name: str = "qwen2.5:7b"
) -> Device:

    # Connect to local Ollama server
    client = OpenAI(
        base_url="http://localhost:11434/v1",
        api_key="ollama"
    )

    for attempt in range(3):
        try:
            response = client.chat.completions.create(
                model=model_name,
                messages=[
                    {
                        "role": "system",
                        "content": EXTRACTION_PROMPT
                    },
                    {
                        "role": "user",
                        "content": text
                    }
                ],
                response_format={"type": "json_object"},
                temperature=0
            )

            result = response.choices[0].message.content

            if not result:
                raise ValueError("Empty response from Ollama")

            device = Device.model_validate_json(result)

            return device

        except Exception as e:
            if attempt == 2:
                raise RuntimeError(
                    f"Extraction failed after 3 attempts: {e}"
                ) from e
