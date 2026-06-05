from config.settings import GROQ_API_KEY, GOOGLE_API_KEY

from langchain_core.prompts import ChatPromptTemplate

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq

from utils.logger import logger


def get_prompt():
    logger.debug("Creating chat prompt template.")
    return ChatPromptTemplate.from_messages([
        (
            "system",
            "Answer as detailed as possible using the context below. "
            "If the answer is not present in the context, say 'I don't know.'\n\n"
            "Context:\n{context}"
        ),
        ("human", "{input}")
    ])


def get_llm(model_provider: str, model: str):
    logger.debug(f"Initializing LLM for {model_provider} - {model}")

    if model_provider == "groq":
        return ChatGroq(
            model=model,
            api_key=GROQ_API_KEY
        )

    elif model_provider == "gemini":
        return ChatGoogleGenerativeAI(
            model=model,
            google_api_key=GOOGLE_API_KEY
        )

    logger.error(f"Unsupported LLM Provider: {model_provider}")
    raise ValueError(f"Unsupported LLM Provider: {model_provider}")


class RetrievalChain:
    def __init__(self, retriever, llm, prompt):
        self.retriever = retriever
        self.llm = llm
        self.prompt = prompt

    def invoke(self, inputs):
        question = inputs["input"]

        docs = self.retriever.invoke(question)

        context = "\n\n".join(
            doc.page_content for doc in docs
        )

        prompt_value = self.prompt.invoke({
            "context": context,
            "input": question
        })

        response = self.llm.invoke(prompt_value)

        return {
            "answer": response.content
        }


def build_llm_chain(model_provider: str, model: str, vectorstore):
    logger.debug(
        f"Building LLM chain for provider: {model_provider}, model: {model}"
    )

    prompt = get_prompt()
    llm = get_llm(model_provider, model)

    retriever = vectorstore.as_retriever(
        search_kwargs={"k": 3}
    )

    return RetrievalChain(
        retriever=retriever,
        llm=llm,
        prompt=prompt
    )