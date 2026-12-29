
import os
from google import genai

# Option 1: Set GEMINI_API_KEY in your Windows environment.
# Option 2: Uncomment the next line and insert your API key.
# os.environ["GEMINI_API_KEY"] = "YOUR_GEMINI_API_KEY"

api_key = os.getenv("GEMINI_API_KEY")



client = genai.Client(api_key="")

try:
    print("\nFetching available Gemini models...\n")

    models = list(client.models.list())

    if not models:
        print("No models were returned for this API key.")

    for index, model in enumerate(models, start=1):
        print("=" * 80)
        print(f"Model #{index}")
        print(f"Name        : {model.name}")
        print(f"Display Name: {model.display_name}")
        print(f"Description : {model.description}")

        # Supported actions, when provided by the API
        actions = getattr(model, "supported_actions", None)
        if actions:
            print(f"Supported Actions: {', '.join(actions)}")

    print("\n" + "=" * 80)
    print(f"Total models returned: {len(models)}")

except Exception as e:
    print(f"Error fetching Gemini models: {e}")

finally:
    client.close()
