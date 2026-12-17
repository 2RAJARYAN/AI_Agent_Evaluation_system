from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

load_dotenv()

model=init_chat_model(model="google_genai:gemma-4-26b-a4b-it")

# response=model.invoke("what is pen, under 20 words")
# print(response)
# print(response.content)
