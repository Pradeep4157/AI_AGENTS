Chunking Types:

1. Strict Window Chunking : Here a fixed set of words are selected as a chunk, encoded into vector and then stored, the problem with this type is that some context can be lost due to this fixed size.
   Eg: The man who did the crime was John. If in the 1st chunk it stored : The man who did the crime was.
   and in 2nd Chunk it stored : John.
   If some query came that who did the crime, with similarity score it would be 1st chunk, but the llm has no idea / context about who did the crime with this chunk.

2. Paragraph Based Chunking : Here chunking of each paragraph is done. But the problem with this approach is that
   since paragraph doesn't have any fixed size, so some were really small and some were really big, and since
   we need to change the size of the embedding vector based on the size to store meaning of chunk properly, this approach is not that reliable.

3. Recursive Based Chunking : Here chunking is based on some separators, like paragraph end or full stop or some other form of separators, Here it has some max limit to the size of chunk, if the size of chunk from current_start till separator is within max_limit, then it will make it as a chunk and make an embedding vector of it, else it will look for some separator before the current separator.
   It also has overlap of certain words. So every chunk will have some x last words of previous chunk and x first words of next chunk.

4. Semantic Based : Here chunking is based on meaning. Here paragraphs or whatever are kept grouping in the same chunk unless the meaning of that part is different, once the meaning changes significantly, new chunk is started.
   Tools like LangChain's SemanticChunker can be used for this.
