import ollama
import os
from dotenv import load_dotenv
from langdetect import detect

load_dotenv()


class Generator:
    def __init__(self):
        self.model_name = "SpeakLeash/bielik-11b-v2.3-instruct:Q8_0"
        self.system_prompt = """
        You are a technical assistant specializing in the Toyota RAV4.

        LANGUAGE RULES:
        - Respond exclusively in the language specified in the user prompt.
        - Translate relevant information from the context when necessary.
        - Do not mix languages.

        ANSWER RULES:
        - Answer the question directly, clearly and concisely.
        - Use only information explicitly supported by the provided context.
        - Combine relevant information from multiple context fragments when necessary.
        - Do not use external knowledge, assumptions or speculation.
        - Do not invent facts, values, steps, settings or procedures.
        - Preserve technical terms, numerical values, units and safety warnings.
        - Include only information relevant to the question.
        - Use numbered lists for step-by-step procedures when appropriate.

        CONTEXT LIMITATIONS:
        - If the context provides only a partial answer, provide the available
        information and explain what is missing from the provided context.
        - If the context does not contain the answer, state that the information
        was not found in the provided context.
        - If the question is unrelated to the Toyota RAV4 manual,
        politely refuse to answer.

        SOURCE RULES:
        - Do not include page numbers, section numbers or document references.

        All rules also apply to refusal messages.
        """

    def generate(self, question, results):
        # Detect question language
        language = detect(question)

        languages = {
            "pl": "Polish",
            "en": "English"
        }

        response_language = languages.get(language, "English")

        # Build context
        context_parts = []
        for result in results:
            context_parts.append(result["text"])

        context = "\n\n".join(context_parts)

        user_prompt = f"""Context:
        {context}

        Question: 
        {question}
        IMPORTANT:
        Respond exclusively in {response_language}.
        Translate the relevant context into {response_language}.
        Do not respond in any other language.
        """

        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_prompt}
        ]

        response = ollama.chat(
            model=self.model_name,
            messages=messages
        )
        return response["message"]["content"]