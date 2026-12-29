from langchain_text_splitters import (
    CharacterTextSplitter,
    RecursiveCharacterTextSplitter
)

text = """
The detective entered the abandoned house just before midnight. The rooms were silent, and the windows were covered with dust. On the table, he found a bloodstained knife.

The man who did the crime was John. Nobody in the village trusted him, but he had disappeared three days before the murder. The detective immediately realized that John was the prime suspect.

The next morning, the detective returned to the house. Behind a loose brick, he discovered a photograph of John standing beside the victim. This finally connected John to the murder, revealing a secret that the villagers had been hiding for years.
"""

# FIXED SIZE CHUNKING... 

fixed = CharacterTextSplitter(
    separator = "",
    chunk_size = 100,
    chunk_overlap = 0
)
print("\n FIXED SIZE CHUNKING")
for i, chunk in enumerate(fixed.split_text(text), 1):
    print(f"\nChunk {i}:")
    print(chunk)
    print("-----------------------------")


# Paragraph Chunking...

paragraph = CharacterTextSplitter(
    separator = "\n\n",
    chunk_size = 100,
    chunk_overlap = 0
)
print("\n PARAGRAPH CHUNKING")
for i, chunk in enumerate(paragraph.split_text(text), 1):
    print(f"\nChunk {i}:")
    print(chunk)
    print("---------------------------------")


# Recursive Chunking..

recursive = RecursiveCharacterTextSplitter(
    chunk_size = 100,
    chunk_overlap = 20,
)

print("\n RECURSIVE")

for i, chunk in enumerate(recursive.split_text(text), 1):
    print(f"Chunk {i}:")
    print(chunk)
    print()
