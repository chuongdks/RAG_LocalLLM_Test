import argparse
import os
import shutil
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.schema.document import Document
from get_embedding_function import get_embedding_function
from langchain_chroma import Chroma
# Pamdas dataframe stuff
import pandas as pd 


CHROMA_PATH = "./chroma_ai_datasets"    # Persist path of Chroma DB
DATA_PATH = "./data"                    # reference file path


def main():
    # Check if the database should be cleared (using the --reset flag).
    parser = argparse.ArgumentParser()
    parser.add_argument("--reset", action="store_true", help="Reset the database.")
    args = parser.parse_args()
    if args.reset:
        print("Clearing Database")
        clear_database()

    # Create (or update) the data store.
    documents = load_csv_documents()
    chunks = split_documents(documents)
    add_to_chroma(chunks)

# Load document from data folder
def load_documents():
    document_loader = PyPDFDirectoryLoader(DATA_PATH)
    return document_loader.load()

# Load csv document from data folder
def load_csv_documents():
    # Basic
    pr_df = pd.read_parquet("hf://datasets/hao-li/AIDev/pull_request.parquet")

    # Comments and reviews
    pr_comments_df = pd.read_parquet("hf://datasets/hao-li/AIDev/pr_comments.parquet")
    pr_reviews_df = pd.read_parquet("hf://datasets/hao-li/AIDev/pr_reviews.parquet")

    # Events
    pr_timeline_df = pd.read_parquet("hf://datasets/hao-li/AIDev/pr_timeline.parquet")
    
    # Step 1: Filter for PRs submitted by an LLM Agent
    agent_prs = pr_df[pr_df['agent'].notnull()] #.sort_values(by='agent')

    # Step 2: Filter PRs that were rejected (not merged)
    rejected_prs = agent_prs[agent_prs['merged_at'].isnull()]
    
    # Get the IDs of rejected pull requests
    rejected_ids = rejected_prs['id']

    # Filter related tables using pr_id
    rejected_comments = pr_comments_df[pr_comments_df['pr_id'].isin(rejected_ids)]
    rejected_reviews = pr_reviews_df[pr_reviews_df['pr_id'].isin(rejected_ids)]
    rejected_timeline = pr_timeline_df[pr_timeline_df['pr_id'].isin(rejected_ids)]
    
    documents = []
    
    
    # Process PR comments datasets
    print("Loading {comment_file}...")
    
    # filter non null comments
    valid_comment_df = rejected_comments[rejected_comments['body'].notna()]

    # Turn them into Document
    for index, row in valid_comment_df.iterrows():
        doc = Document(
            page_content = str(row['body']),
            metadata=
            {
                "source": "pr_comments",
                "pr_id": row['pr_id'],
                "user_id": row['user_id']
            }
        )
        documents.append(doc)
            
    # Process PR reviews datasets
    print("Loading {reviews_file}...")
    
    # filter non null review
    valid_review_df = rejected_reviews[rejected_reviews['body'].notna()]

    # Turn them into Document
    for index, row in valid_review_df.iterrows():
        doc = Document(
            page_content = str(row['body']),
            metadata=
            {
                "source": "pr_reviews",
                "pr_id": row['pr_id'],
                "user": row['user'],
                "state": row['state']
            }
        )
        documents.append(doc)
    
    # return the documents list
    print(f"Total documents created: {len(documents)}")
    return documents

    
    
# Splitting the document
def split_documents(documents: list[Document]):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=80,
        length_function=len,
        is_separator_regex=False,
    )
    return text_splitter.split_documents(documents)

# Add the embedded text to a vector database
def add_to_chroma(chunks: list[Document]):
    # Load the existing database.
    db = Chroma(
        persist_directory=CHROMA_PATH, embedding_function=get_embedding_function()
    )

    # Calculate Page IDs. REPLACE WITH calculate_chunk_ids() or calculate_chunk_ids_csv()
    chunks_with_ids = calculate_chunk_ids_csv(chunks)

    # Add or Update the documents by checking if chunk has ID
    existing_items = db.get(include=[])  # IDs are always included by default
    existing_ids = set(existing_items["ids"])   # use sets to check if item is inside a set is faster
    print(f"Number of existing documents in DB: {len(existing_ids)}")

    # Only add documents that don't exist in the DB or first timer
    new_chunks = []
    for chunk in chunks_with_ids:
        if chunk.metadata["id"] not in existing_ids:
            new_chunks.append(chunk)

    # Adding new chunk if new id is found
    if len(new_chunks):
        print(f"Adding new documents: {len(new_chunks)}")
        new_chunk_ids = [chunk.metadata["id"] for chunk in new_chunks]
        db.add_documents(new_chunks, ids=new_chunk_ids)
    else:
        print("No new documents to add")

# Create IDs like "data/monopoly.pdf:6:2" *(Page Source : Page Number : Chunk Index) for each chunk 
def calculate_chunk_ids(chunks):
    last_page_id = None
    current_chunk_index = 0

    for chunk in chunks:
        source = chunk.metadata.get("source")
        page = chunk.metadata.get("page")
        current_page_id = f"{source}:{page}"

        # If the page ID is the same as the last one, increment the index.
        if current_page_id == last_page_id:
            current_chunk_index += 1
        else:
            current_chunk_index = 0

        # Final chunk ID.
        chunk_id = f"{current_page_id}:{current_chunk_index}"
        last_page_id = current_page_id

        # Add it to the page meta-data.
        chunk.metadata["id"] = chunk_id

    return chunks

# Create IDs for csv like 
def calculate_chunk_ids_csv(chunks):
    last_doc_id = None
    current_chunk_index = 0

    for chunk in chunks:
        source = chunk.metadata.get("source")   # Source is pr_comments or pr_reviews
        pr_id  = chunk.metadata.get("pr_id ")   #  pr_id replace pages      
        current_doc_id = f"{source}:{pr_id}"

        # If the page ID is the same as the last one, increment the index.
        if current_doc_id == last_doc_id:
            current_chunk_index += 1
        else:
            current_chunk_index = 0

        # Final chunk ID.
        chunk_id = f"{current_doc_id}:{current_chunk_index}"
        last_doc_id = current_doc_id

        # Add it to the page meta-data.
        chunk.metadata["id"] = chunk_id

    return chunks

# clear chroma database
def clear_database():
    if os.path.exists(CHROMA_PATH):
        shutil.rmtree(CHROMA_PATH)


if __name__ == "__main__":
    main()
