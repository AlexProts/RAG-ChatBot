#main.py
import PyPDF2
from openai import OpenAI
from config.config import OPENROUTER_API_KEY
from config.logging_config import setup_logging

setup_logging()

MODEL = "z-ai/glm-4.5-air:free"
BASE_URL = "https://openrouter.ai/api/v1"
PDF_PATH = r"/RAG_System_Architecture.pdf"
QUESTION = "О чем проект, который описывается в файле?"

with open(PDF_PATH, "rb") as file:
    reader = PyPDF2.PdfReader(file)
    contents = ""
    for page in reader.pages:
        contents += page.extract_text()

client = OpenAI(base_url=BASE_URL, api_key=OPENROUTER_API_KEY)

completion = client.chat.completions.create(
    model=MODEL,
    messages=[
        {
            "role": "system",
            "content": (
                "Ты - чат бот отвечающий на вопросы по содержимому pdf файла. "
                "Отвечай чётко, опираясь только на содержимое файла.\n\n"
                f"Содержимое PDF:\n\n{contents}"
            )
        },
        {"role": "user", "content": QUESTION}
    ]
)

print(completion.choices[0].message.content)