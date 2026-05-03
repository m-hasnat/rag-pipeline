import os
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser


def prompt_template():
    # Builds a prompt that instructs the model to answer using only the retrieved context
    TEMPLATE = '''
        Answer the following question:
        {question}

        To answer the question, use only the following context:
        {context}

        At the end of the response, specify the name of the lesson this context is taken from in the format:
        Resources: *Lesson Name*
        where *Lecture Name* should be substituted with the name of all resource lessons.
        '''
    return PromptTemplate.from_template(TEMPLATE)


def open_ai_chat():
    # Returns a ChatOpenAI instance using GPT-4
    return ChatOpenAI(
        model="gpt-4",
        openai_api_key=os.environ["OPENAI_API_KEY"],
        seed=365,
        max_tokens=250
    )


def build_chain(retriever):
    # Assembles the RAG chain: retriever → prompt → chat model → string output
    template_prompt = prompt_template()
    chat = open_ai_chat()
    return (
        {"context": retriever, "question": RunnablePassthrough()}
        | template_prompt
        | chat
        | StrOutputParser()
    )
