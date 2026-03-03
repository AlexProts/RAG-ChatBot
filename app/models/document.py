from dataclasses import dataclass

@dataclass(frozen=True)
class MetaData:
    page_number: int
    source: str

@dataclass
class PageContent:
    text: str
    metadata: MetaData

@dataclass
class ChunkContent:
    text: str
    metadata: MetaData

@dataclass
class VectorizedChunk:
    chunk: ChunkContent
    embedding: list[float]