# MainVisualizer 功能增强设计文档

## 基于 MIRIX 架构的模块迁移与增强方案

---

## 一、MIRIX 核心架构总结

### 1.1 项目技术栈

- **后端框架**: FastAPI + SQLAlchemy
- **数据库**: PostgreSQL + pgvector (向量搜索) + Redis (缓存)
- **LLM支持**: OpenAI, Anthropic, Google AI (Gemini), Azure OpenAI, Ollama
- **嵌入模型**: OpenAI, Google AI, Azure, Ollama, 自定义端点
- **搜索能力**: BM25 全文搜索 + 向量相似度搜索 (混合检索)

### 1.2 六种记忆类型架构

| 记忆类型 | 用途 | 核心字段 | MainVisualizer对应 |
|---------|------|---------|-------------------|
| **Core Memory** | 用户偏好/身份信息 | label, value, limit | 建议新增: UserProfile |
| **Episodic Memory** | 时间戳事件记录 | occurred_at, actor, event_type, summary, details | 现有: fs1-fs5 层级 |
| **Semantic Memory** | 概念知识/人物信息 | name, summary, details, source | 建议新增: ConceptMemory |
| **Procedural Memory** | 流程步骤 | entry_type, summary, steps | 建议新增: WorkflowMemory |
| **Resource Memory** | 文档/文件资源 | title, summary, resource_type, content | 现有: 可复用 Admina 输出 |
| **Knowledge Vault** | 敏感信息 | caption, source, sensitivity, secret_value | 可选: 根据需求添加 |

### 1.3 核心代码文件结构

```
mirix/
├── agent/
│   ├── agent.py              # Agent基类 (168KB) - 核心逻辑
│   ├── meta_agent.py         # 多代理协调器 (20KB)
│   └── *_memory_agent.py     # 各类型记忆代理
├── services/
│   ├── episodic_memory_manager.py   # 事件记忆管理 (75KB) - 关键
│   ├── semantic_memory_manager.py   # 语义记忆管理 (63KB)
│   └── *_memory_manager.py          # 其他记忆管理器
├── functions/function_sets/
│   ├── base.py               # 基础工具 (15KB)
│   └── memory_tools.py       # 记忆工具 (44KB) - 关键
├── orm/
│   └── episodic_memory.py    # ORM模型定义
├── schemas/
│   └── episodic_memory.py    # Pydantic 数据模型
├── embeddings.py             # 嵌入模型工厂 (13KB)
└── topic_extraction.py       # 话题提取 (4KB)
```

---

## 二、可移植模块分析

### 2.1 高优先级移植模块

#### 模块 A: 语义记忆分类系统

**源代码位置**:
- `mirix/orm/semantic_memory.py`
- `mirix/services/semantic_memory_manager.py`
- `mirix/schemas/semantic_memory.py`

**功能说明**:
存储关于人物、概念、组织的结构化知识，支持 BM25 和向量搜索。

**移植建议**:
```python
# MainVisualizer 适配 - semantic_memory.py

from sqlalchemy import String, JSON, DateTime
from sqlalchemy.orm import Mapped, mapped_column
from pgvector.sqlalchemy import Vector

class SemanticMemory(Base):
    """语义记忆 - 存储概念和人物知识"""

    __tablename__ = "semantic_memory"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    name: Mapped[str] = mapped_column(String, nullable=False)  # 概念/人物名称
    summary: Mapped[str] = mapped_column(String, nullable=False)  # 简要描述
    details: Mapped[str] = mapped_column(String, nullable=True)  # 详细信息
    source: Mapped[str] = mapped_column(String, nullable=True)  # 信息来源

    # 向量嵌入
    summary_embedding = mapped_column(Vector(3072), nullable=True)
    details_embedding = mapped_column(Vector(3072), nullable=True)

    # 元数据
    filter_tags: Mapped[dict] = mapped_column(JSON, nullable=True)
    created_at: Mapped[DateTime] = mapped_column(DateTime, default=datetime.utcnow)
    last_modify: Mapped[dict] = mapped_column(JSON, nullable=False)
```

**与 MainVisualizer 集成点**:
- Cardina 模块输出语义分类标签时，写入此表
- EMA 接口查询时，结合 fs 层级数据和语义记忆

---

#### 模块 B: Core Memory 系统

**源代码位置**:
- `mirix/orm/block.py`
- `mirix/services/block_manager.py`
- `mirix/schemas/block.py`

**功能说明**:
存储常驻用户信息（偏好、身份），每次对话自动注入 LLM 上下文。

**关键代码片段** (`mirix/orm/block.py`):
```python
class Block(SqlalchemyBase, UserMixin):
    """Memory block with user-scoped ownership"""

    __tablename__ = "blocks"

    label: Mapped[str] = mapped_column(String, nullable=False)  # "human" or "persona"
    value: Mapped[str] = mapped_column(String, nullable=False)  # 内容
    limit: Mapped[int] = mapped_column(default=2000)  # 字符限制
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id"))
```

**MainVisualizer 适配**:
```python
# MainVisualizer - core_memory.py

class CoreMemoryBlock:
    """常驻用户信息块"""

    def __init__(self, label: str, value: str, limit: int = 2000):
        self.label = label  # "user_profile" | "assistant_persona" | "preferences"
        self.value = value
        self.limit = limit

    def append(self, content: str) -> Optional[str]:
        """追加内容，超限返回错误"""
        new_value = f"{self.value}\n{content}".strip()
        if len(new_value) > self.limit:
            return f"超过 {self.limit} 字符限制"
        self.value = new_value
        return None

    def rewrite(self, content: str) -> Optional[str]:
        """重写内容"""
        if len(content) > self.limit:
            return f"超过 {self.limit} 字符限制"
        self.value = content
        return None
```

**集成到 EMA**:
```python
class EMAInterface:
    def __init__(self, core_memory: Dict[str, CoreMemoryBlock]):
        self.core_memory = core_memory

    def get_initial_sync(self) -> str:
        """初始同步时注入 Core Memory"""
        return "\n".join([
            f"### {label}\n{block.value}"
            for label, block in self.core_memory.items()
        ])
```

---

#### 模块 C: Active Retrieval 机制

**源代码位置**:
- `mirix/agent/agent.py` (第 1784-2000 行 `step` 方法)
- `mirix/topic_extraction.py`
- `mirix/functions/function_sets/base.py` (`search_in_memory` 函数)

**功能说明**:
自动从用户查询中提取话题，检索所有记忆组件，将结果注入 LLM 上下文。

**关键实现逻辑**:
```python
# 话题提取 (topic_extraction.py)
def extract_topics_with_ollama(messages: List[Dict], model_name: str) -> Optional[str]:
    """使用 Ollama 提取话题"""
    payload = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": "提取话题，用 ';' 分隔"},
            {"role": "user", "content": f"对话: {conversation}"}
        ]
    }
    # 返回 "topic1; topic2; topic3"

# 记忆检索 (base.py - search_in_memory)
def search_in_memory(
    self, memory_type: str, query: str,
    search_field: str, search_method: str,
    include_faded: bool = False
) -> Tuple[List[dict], int]:
    """统一记忆搜索接口"""

    if memory_type == "all":
        # 并行搜索所有记忆类型
        results = []
        results += self.episodic_memory_manager.list_episodic_memory(...)
        results += self.semantic_memory_manager.list_semantic_items(...)
        results += self.procedural_memory_manager.list_procedures(...)
        results += self.resource_memory_manager.list_resources(...)
        results += self.knowledge_memory_manager.list_knowledge(...)
        return results
```

**MainVisualizer 适配设计**:
```python
# MainVisualizer - active_retrieval.py

from typing import List, Dict, Optional
from concurrent.futures import ThreadPoolExecutor

class ActiveRetriever:
    """主动检索器 - 自动检索相关记忆"""

    def __init__(
        self,
        topic_extractor,       # 话题提取器 (Ollama/LLM)
        fs_storage,            # fs1-fs5 时间聚合存储
        semantic_storage,      # 语义记忆存储
        embedding_model        # 嵌入模型
    ):
        self.topic_extractor = topic_extractor
        self.fs_storage = fs_storage
        self.semantic_storage = semantic_storage
        self.embedding_model = embedding_model

    def retrieve(
        self,
        query: str,
        time_range: Optional[tuple] = None,
        search_method: str = "hybrid"  # "bm25" | "embedding" | "hybrid"
    ) -> Dict[str, List]:
        """主动检索记忆"""

        # 1. 提取话题
        topics = self.topic_extractor.extract(query)

        # 2. 并行检索各记忆源
        with ThreadPoolExecutor() as executor:
            fs_future = executor.submit(
                self._search_fs_layers, topics, time_range
            )
            semantic_future = executor.submit(
                self._search_semantic, topics, search_method
            )

        return {
            "temporal_events": fs_future.result(),
            "semantic_knowledge": semantic_future.result(),
            "topics": topics
        }

    def _search_fs_layers(self, topics: str, time_range: tuple) -> List[dict]:
        """根据时间范围选择合适的 fs 层级"""
        # 实现 MainVisualizer 的五层时间聚合搜索
        pass

    def _search_semantic(self, topics: str, method: str) -> List[dict]:
        """搜索语义记忆"""
        if method == "hybrid":
            # BM25 + 向量混合搜索
            bm25_results = self.semantic_storage.search_bm25(topics)
            vector_results = self.semantic_storage.search_vector(
                self.embedding_model.encode(topics)
            )
            return self._merge_results(bm25_results, vector_results)
        pass
```

---

### 2.2 混合搜索实现 (BM25 + Vector)

**源代码位置**:
- `mirix/services/episodic_memory_manager.py` (第 997-1361 行)

**关键实现**:
```python
# PostgreSQL 原生全文搜索 + 向量搜索

def _postgresql_fulltext_search(self, session, query_text, search_field, limit):
    """PostgreSQL BM25-like 全文搜索"""

    # 构建 tsquery
    tsquery_parts = []
    for word in query_text.split():
        if len(word) >= 3:
            tsquery_parts.append(f"('{word}' | '{word}':*)")  # 前缀匹配

    # 使用 ts_rank_cd 排序
    sql = f"""
        SELECT *, ts_rank_cd(
            setweight(to_tsvector('english', summary), 'A') ||
            setweight(to_tsvector('english', details), 'B'),
            to_tsquery('english', :tsquery), 32
        ) as rank_score
        FROM episodic_memory
        WHERE to_tsvector('english', summary || ' ' || details) @@ to_tsquery('english', :tsquery)
        ORDER BY rank_score DESC
        LIMIT :limit
    """
    return session.execute(text(sql), {"tsquery": " & ".join(tsquery_parts), "limit": limit})

# 向量相似度搜索
def _vector_search(self, session, query_embedding, limit):
    """pgvector 向量搜索"""
    return session.query(EpisodicEvent).order_by(
        EpisodicEvent.details_embedding.cosine_distance(query_embedding)
    ).limit(limit).all()
```

**MainVisualizer 适配**:
```python
# MainVisualizer - hybrid_search.py

from sqlalchemy import text
from typing import List, Tuple
import numpy as np

class HybridSearchEngine:
    """混合搜索引擎 - 结合 BM25 和向量搜索"""

    def __init__(self, session_maker, embedding_model):
        self.session_maker = session_maker
        self.embedding_model = embedding_model

    def search(
        self,
        query: str,
        table_name: str,
        text_fields: List[str],
        vector_field: str,
        limit: int = 50,
        bm25_weight: float = 0.4,
        vector_weight: float = 0.6
    ) -> List[Tuple[str, float]]:
        """混合搜索"""

        with self.session_maker() as session:
            # BM25 搜索
            bm25_results = self._bm25_search(session, query, table_name, text_fields, limit * 2)

            # 向量搜索
            query_embedding = self.embedding_model.encode(query)
            vector_results = self._vector_search(session, query_embedding, table_name, vector_field, limit * 2)

            # 融合结果 (Reciprocal Rank Fusion)
            return self._rrf_fusion(bm25_results, vector_results, limit, bm25_weight, vector_weight)

    def _bm25_search(self, session, query: str, table: str, fields: List[str], limit: int):
        """PostgreSQL 全文搜索"""
        tsvector = " || ".join([f"to_tsvector('english', coalesce({f}, ''))" for f in fields])
        sql = f"""
            SELECT id, ts_rank_cd({tsvector}, plainto_tsquery('english', :query)) as score
            FROM {table}
            WHERE {tsvector} @@ plainto_tsquery('english', :query)
            ORDER BY score DESC
            LIMIT :limit
        """
        return session.execute(text(sql), {"query": query, "limit": limit}).fetchall()

    def _vector_search(self, session, embedding: np.ndarray, table: str, field: str, limit: int):
        """pgvector 向量搜索"""
        sql = f"""
            SELECT id, 1 - ({field} <=> :embedding::vector) as score
            FROM {table}
            WHERE {field} IS NOT NULL
            ORDER BY {field} <=> :embedding::vector
            LIMIT :limit
        """
        return session.execute(text(sql), {"embedding": embedding.tolist(), "limit": limit}).fetchall()

    def _rrf_fusion(self, bm25: List, vector: List, limit: int, bm25_w: float, vec_w: float):
        """Reciprocal Rank Fusion 结果融合"""
        scores = {}
        k = 60  # RRF 常数

        for rank, (id_, _) in enumerate(bm25):
            scores[id_] = scores.get(id_, 0) + bm25_w * (1 / (k + rank + 1))

        for rank, (id_, _) in enumerate(vector):
            scores[id_] = scores.get(id_, 0) + vec_w * (1 / (k + rank + 1))

        sorted_results = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return sorted_results[:limit]
```

---

### 2.3 嵌入模型工厂

**源代码位置**: `mirix/embeddings.py`

**支持的模型**:
- OpenAI (text-embedding-004, text-embedding-3-small/large)
- Google AI (text-embedding-004)
- Azure OpenAI
- Ollama (本地)
- 自定义 HTTP 端点

**MainVisualizer 适配**:
```python
# MainVisualizer - embeddings.py

from typing import List, Optional
from abc import ABC, abstractmethod

class EmbeddingModel(ABC):
    @abstractmethod
    def encode(self, text: str) -> List[float]:
        pass

class OpenAIEmbedding(EmbeddingModel):
    def __init__(self, api_key: str, model: str = "text-embedding-3-small"):
        from openai import OpenAI
        self.client = OpenAI(api_key=api_key)
        self.model = model

    def encode(self, text: str) -> List[float]:
        response = self.client.embeddings.create(input=text, model=self.model)
        return response.data[0].embedding

class OllamaEmbedding(EmbeddingModel):
    def __init__(self, base_url: str = "http://localhost:11434", model: str = "nomic-embed-text"):
        self.base_url = base_url
        self.model = model

    def encode(self, text: str) -> List[float]:
        import httpx
        response = httpx.post(
            f"{self.base_url}/api/embeddings",
            json={"model": self.model, "prompt": text}
        )
        return response.json()["embedding"]

def create_embedding_model(config: dict) -> EmbeddingModel:
    """嵌入模型工厂"""
    provider = config.get("provider", "openai")
    if provider == "openai":
        return OpenAIEmbedding(config["api_key"], config.get("model", "text-embedding-3-small"))
    elif provider == "ollama":
        return OllamaEmbedding(config.get("base_url"), config.get("model"))
    else:
        raise ValueError(f"Unknown provider: {provider}")
```

---

## 三、MainVisualizer 增强架构设计

### 3.1 整体架构图

```
┌─────────────────────────────────────────────────────────────────┐
│                        EMA Interface                             │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────────────┐  │
│  │ get_initial  │  │ active_      │  │ query_activities()   │  │
│  │ _sync()      │  │ retrieve()   │  │                      │  │
│  └──────────────┘  └──────────────┘  └──────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                    Active Retrieval Layer                        │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────────────┐  │
│  │ Topic        │  │ Hybrid       │  │ Memory Decay         │  │
│  │ Extractor    │  │ Search       │  │ Filter               │  │
│  └──────────────┘  └──────────────┘  └──────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
                              │
          ┌───────────────────┼───────────────────┐
          ▼                   ▼                   ▼
┌─────────────────┐ ┌─────────────────┐ ┌─────────────────┐
│   Core Memory   │ │ Time Aggregation│ │ Semantic Memory │
│   (常驻用户)    │ │ (fs1-fs5)       │ │ (概念知识)      │
│                 │ │                 │ │                 │
│ - user_profile  │ │ - fs1: 实时    │ │ - persons       │
│ - preferences   │ │ - fs2: 日报    │ │ - concepts      │
│ - persona       │ │ - fs3: 周记    │ │ - organizations │
│                 │ │ - fs4: 月记    │ │                 │
│                 │ │ - fs5: 年记    │ │                 │
└─────────────────┘ └─────────────────┘ └─────────────────┘
          │                   │                   │
          └───────────────────┼───────────────────┘
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                      Storage Layer                               │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────────────┐  │
│  │ PostgreSQL   │  │ pgvector     │  │ Redis Cache          │  │
│  │ + GIN Index  │  │ (HNSW)       │  │ (RediSearch)         │  │
│  └──────────────┘  └──────────────┘  └──────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
```

### 3.2 数据库 Schema 扩展

```sql
-- 语义记忆表
CREATE TABLE semantic_memory (
    id VARCHAR PRIMARY KEY,
    name VARCHAR NOT NULL,                    -- 概念/人物名称
    summary VARCHAR NOT NULL,                 -- 简要描述
    details TEXT,                             -- 详细信息
    source VARCHAR,                           -- 信息来源
    memory_type VARCHAR DEFAULT 'concept',    -- person | concept | organization

    -- 向量嵌入 (pgvector)
    summary_embedding vector(3072),
    details_embedding vector(3072),

    -- 元数据
    filter_tags JSONB,
    created_at TIMESTAMP DEFAULT NOW(),
    updated_at TIMESTAMP DEFAULT NOW(),
    last_modify JSONB NOT NULL,

    -- 多租户
    organization_id VARCHAR REFERENCES organizations(id),
    user_id VARCHAR REFERENCES users(id)
);

-- 全文搜索索引
CREATE INDEX ix_semantic_memory_fts ON semantic_memory
    USING GIN (to_tsvector('english', name || ' ' || summary || ' ' || COALESCE(details, '')));

-- 向量搜索索引
CREATE INDEX ix_semantic_memory_summary_vec ON semantic_memory
    USING hnsw (summary_embedding vector_cosine_ops);

-- Core Memory 表
CREATE TABLE core_memory_blocks (
    id VARCHAR PRIMARY KEY,
    label VARCHAR NOT NULL,                   -- user_profile | persona | preferences
    value TEXT NOT NULL,
    char_limit INTEGER DEFAULT 2000,

    user_id VARCHAR REFERENCES users(id),
    created_at TIMESTAMP DEFAULT NOW(),
    updated_at TIMESTAMP DEFAULT NOW(),

    UNIQUE(user_id, label)
);
```

### 3.3 模块交互流程

```
用户查询: "上周我和 John 开会讨论了什么?"

1. EMA.active_retrieve(query)
   │
   ├─► TopicExtractor.extract(query)
   │   └─► 返回: ["John", "会议", "上周"]
   │
   ├─► TimeParser.parse(query)
   │   └─► 返回: (2024-01-15, 2024-01-21)
   │
   ├─► HybridSearch (并行执行)
   │   ├─► FSLayer.search("fs2", time_range, topics)
   │   │   └─► 返回: 上周相关事件
   │   │
   │   └─► SemanticMemory.search("John")
   │       └─► 返回: John 的人物信息
   │
   └─► CoreMemory.get_blocks()
       └─► 返回: 用户偏好信息

2. 结果聚合 & 格式化
   │
   └─► LLM Context Injection
       ├─► Core Memory (常驻)
       ├─► Semantic: "John - 项目经理, 负责前端团队..."
       └─► Temporal: "1月17日 14:00 与John开会讨论UI设计..."
```

---

## 四、实施优先级建议

### Phase 1: 基础增强 (2-3周工作量)

1. **语义记忆表和 Manager** (可直接移植)
   - 复制 `mirix/orm/semantic_memory.py`
   - 复制 `mirix/services/semantic_memory_manager.py`
   - 适配数据库连接

2. **混合搜索引擎**
   - 移植 BM25 搜索逻辑
   - 集成 pgvector 向量搜索
   - 实现 RRF 结果融合

3. **嵌入模型工厂**
   - 移植 `mirix/embeddings.py` 中的工厂模式

### Phase 2: 用户画像 (1-2周)

1. **Core Memory 系统**
   - 实现 Block 管理器
   - 集成到 EMA 初始同步

2. **话题提取器**
   - 移植 `topic_extraction.py`
   - 配置 Ollama 或使用轻量 LLM

### Phase 3: Active Retrieval (2-3周)

1. **Active Retriever 类**
   - 整合话题提取
   - 实现多源并行检索
   - 结果合并与排序

2. **EMA 接口增强**
   - 添加 `active_retrieve()` 方法
   - 集成到对话流程

### Phase 4: 高级功能 (可选)

1. **Procedural Memory** - 工作流程记录
2. **Knowledge Vault** - 敏感信息管理
3. **Memory Decay** - 记忆衰减机制

---

## 五、代码移植清单

| 源文件 | 目标改动 | 复杂度 | 依赖 |
|-------|---------|-------|------|
| `mirix/orm/semantic_memory.py` | 直接复制，修改 imports | 低 | pgvector, SQLAlchemy |
| `mirix/services/semantic_memory_manager.py` | 复制核心方法 | 中 | 嵌入模型 |
| `mirix/embeddings.py` | 复制工厂模式 | 低 | openai, httpx |
| `mirix/topic_extraction.py` | 直接复制 | 低 | requests |
| `mirix/functions/function_sets/base.py:search_in_memory` | 提取搜索逻辑 | 中 | Manager 类 |
| `mirix/services/episodic_memory_manager.py:_postgresql_fulltext_search` | 复制 SQL 逻辑 | 中 | PostgreSQL |
| `mirix/orm/block.py` | 复制 Block 模型 | 低 | SQLAlchemy |
| `mirix/services/block_manager.py` | 复制核心方法 | 中 | - |

---

## 六、关键设计决策

### 6.1 保持 MainVisualizer 的优势

1. **保留 ti 级联推理** - 这是成本控制的核心竞争力
2. **保留 fs1-fs5 时间聚合** - 适合长期趋势分析
3. **保留 ManicTime 数据源** - 丰富的元数据

### 6.2 借鉴 MIRIX 的设计

1. **添加语义分类维度** - 补充 fs 层级的横向分类
2. **实现 Active Retrieval** - 减少用户显式操作
3. **引入 Core Memory** - 常驻用户信息注入
4. **混合搜索** - BM25 + Vector 提升检索质量

### 6.3 架构融合原则

```
MainVisualizer (时间导向) + MIRIX (语义导向) = 双维度混合架构

时间维度 (保留):
  fs1 → fs2 → fs3 → fs4 → fs5
  实时    日报    周记    月记    年记

语义维度 (新增):
  Semantic Memory (概念/人物)
  Core Memory (用户画像)
  Procedural Memory (工作流程) [可选]

检索维度 (增强):
  Active Retrieval (自动检索)
  Hybrid Search (BM25 + Vector)
```

---

## 七、总结

MIRIX 项目提供了成熟的多类型记忆管理系统，其核心价值在于:

1. **语义记忆分类** - 结构化存储概念、人物、组织知识
2. **Active Retrieval** - 自动话题提取和记忆注入
3. **混合搜索** - BM25 + Vector 双模式检索
4. **Core Memory** - 常驻用户画像

MainVisualizer 可以在保持其 ti 级联推理和 fs 时间聚合优势的基础上，移植上述模块实现功能增强。建议按 Phase 1-4 的优先级逐步实施，确保系统稳定性和可维护性。
