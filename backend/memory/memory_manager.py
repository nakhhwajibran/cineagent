import os
import tiktoken
from langchain_core.messages import BaseMessage, SystemMessage, HumanMessage
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

load_dotenv()

# Load the tokenizer
# cl100k_base is used by gpt-4o, gpt-4o-mini, gpt-4

encoder = tiktoken.get_encoding("cl100k_base")

MAX_TOKENS = int(os.getenv("MAX_CONTEXT_TOKENS", 8000))

RECENT_MESSAGES_TO_KEEP = 4

def count_tokens(messages: list[BaseMessage]) -> int:
    """
    Count total tokens across all messages.
    Each message has ~4 tokens of overhead for role/formatting
    """

    total = 0
    for msg in messages:
        total += 4
        total += len(encoder.encode(str(msg.content)))
    return total

def is_context_full(messages: list[BaseMessage]) -> bool:
    """
    Returns True if messages are taking up
    more than 75% of our token limit. 
    We compress at 75% - not 100% - as a safety buffer.
    """
    current_tokens = count_tokens(messages)
    threshold = int(MAX_TOKENS*0.75)
    return current_tokens > threshold

def summarize_messages(messages: list[BaseMessage]) -> str:
    """
    Ask the LLM to summarize a list of messages into 
    one short paragraph.
    """

    llm = ChatOpenAI(
        model = os.getenv("OPENAI_MODEL"),
        temperature=0
    )

    #Format message as readable text for the LLM
    conversation_text = "\n".join([
        f"{type(msg).__name__}: {str(msg.content)[:300]}"
        for msg in messages
    ])

    response = llm.invoke([
        SystemMessage(content="""
                Summarize this conversation history concisely.
                Keep: key decisions, important facts, scripts created.
                Discard: pleasantries, repeated information.
                Write 2-3 sentences maximum.
            """),
            HumanMessage(content=f"Summarize : \n\n{conversation_text}")
    ])

    return response.content


def compress_messages(messages : list[BaseMessage]) -> list[BaseMessage]:
    """
        Main compression function.
        If context is too full → summarize old messages.
        Always keeps the most recent messages intact.

        Before: [msg1, msg2, msg3, msg4, msg5, msg6]
        After:  [SystemMessage(summary of msg1-4), msg5, msg6]
    """

    if not is_context_full(messages):
        return messages
    
    recent = messages[-RECENT_MESSAGES_TO_KEEP:]
    old = messages[:-RECENT_MESSAGES_TO_KEEP]

    if not old:
        return messages
    
    summary_text = summarize_messages(old)

    #replace old messages with one summary mesasge

    summary_message = SystemMessage(
        content=f"[Conversation summary]: {summary_text}"
    )

    compressed = [summary_message] + recent

    print(f"✅ Compressed: {count_tokens(messages)} → {count_tokens(compressed)} tokens")

    return compressed


from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_core.documents import Document
from datetime import datetime


class LongTermMemory:
    """
    Persistent memory using ChromaDB
    survives server restarts
    Searchable by meaning not just keywords. 
    """

    def __init__(self):
        persist_dir = os.getenv("CHROMA_PERSIST_DIR", "./data/chroma_db")
        os.makedirs(persist_dir, exist_ok=True)

        # Embedding model converts text → vectors
        self.embedding = OpenAIEmbeddings(
            model="text-embedding-3-small"
        )

        self.store = Chroma(
            embedding_function=self.embedding,
            persist_directory=persist_dir,
            collection_name="cineagent_memory"
        )


    def save(self, content: str , metadata : dict = None) -> str:
        """
        Save any text to long-term memory.
        ChromaDB automatically converts it to a vector.
        """
        
        doc_metadata = {
            'timestamp' : datetime.now().isoformat(),
            'type' : 'general'
        }

        if metadata:
            doc_metadata.update(metadata)

        
        doc = Document(
            page_content=content,
            metadata= doc_metadata
        )

        ids = self.store.add_documents([doc])
        return f"Saved with id: {ids[0]}"


    def search(self, query: str, k : int = 3) -> list[dict]:
        """
        Search memory by meaning
        k = number of result to return
        """

        results = self.store.similarity_search_with_score(query, k=k)

        return [
            {
                'content' : doc.page_content,
                'metadata' : doc.metadata,
                'similarity': round(float(score), 3)
            } 
            for doc, score in results
        ]


    def save_script(self, title:str, script: str):
        """
        Save a completed script to memory.
        """

        self.save(content=f"Title: {title}\n\n{script}", metadata={"type":"script", "title":title})

# Singleton instance — created once, reused everywhere
long_term_memory = LongTermMemory()