# 可移植代码模块详细说明

## 模块一：语义记忆系统 (Semantic Memory)

### 1.1 ORM 模型

**源文件**: `mirix/orm/semantic_memory.py`

```python
# 完整可移植代码

from datetime import datetime
from typing import Optional
from sqlalchemy import String, JSON, DateTime, ForeignKey, Index, text
from sqlalchemy.orm import Mapped, mapped_column

class SemanticMemoryItem:
    """语义记忆项 - 存储概念、人物、组织知识"""

    __tablename__ = "semantic_memory"

    id: Mapped[str] = mapped_column(String, primary_key=True)

    # 核心字段
    name: Mapped[str] = mapped_column(String, nullable=False)
    summary: Mapped[str] = mapped_column(String, nullable=False)
    details: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    source: Mapped[Optional[str]] = mapped_column(String, nullable=True)

    # 分类标签
    memory_type: Mapped[str] = mapped_column(
        String, default="concept"  # person | concept | organization | place
    )
    filter_tags: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)

    # 向量嵌入 (需要 pgvector)
    # summary_embedding = mapped_column(Vector(3072), nullable=True)
    # details_embedding = mapped_column(Vector(3072), nullable=True)

    # 时间戳
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    # 修改记录
    last_modify: Mapped[dict] = mapped_column(
        JSON,
        nullable=False,
        default=lambda: {"timestamp": datetime.utcnow().isoformat(), "operation": "created"}
    )

    # 多租户
    organization_id: Mapped[Optional[str]] = mapped_column(String, ForeignKey("organizations.id"))
    user_id: Mapped[Optional[str]] = mapped_column(String, ForeignKey("users.id"))
```

### 1.2 服务管理器

**源文件**: `mirix/services/semantic_memory_manager.py`

**关键方法摘录**:

```python
class SemanticMemoryManager:
    """语义记忆管理器"""

    def __init__(self, session_maker, embedding_model):
        self.session_maker = session_maker
        self.embedding_model = embedding_model

    def create_item(
        self,
        name: str,
        summary: str,
        details: Optional[str] = None,
        source: Optional[str] = None,
        memory_type: str = "concept",
        user_id: Optional[str] = None
    ) -> SemanticMemoryItem:
        """创建语义记忆项"""
        item_id = f"sem-{uuid.uuid4().hex[:12]}"

        # 生成嵌入
        summary_embedding = self.embedding_model.encode(summary) if summary else None
        details_embedding = self.embedding_model.encode(details) if details else None

        item = SemanticMemoryItem(
            id=item_id,
            name=name,
            summary=summary,
            details=details,
            source=source,
            memory_type=memory_type,
            summary_embedding=summary_embedding,
            details_embedding=details_embedding,
            user_id=user_id
        )

        with self.session_maker() as session:
            session.add(item)
            session.commit()
            session.refresh(item)
            return item

    def search(
        self,
        query: str,
        search_field: str = "summary",  # summary | details | name
        search_method: str = "hybrid",   # bm25 | embedding | hybrid
        limit: int = 20,
        user_id: Optional[str] = None,
        memory_type: Optional[str] = None
    ) -> List[SemanticMemoryItem]:
        """搜索语义记忆"""

        with self.session_maker() as session:
            if search_method == "bm25":
                return self._bm25_search(session, query, search_field, limit, user_id, memory_type)
            elif search_method == "embedding":
                return self._vector_search(session, query, search_field, limit, user_id, memory_type)
            else:
                # 混合搜索
                bm25_results = self._bm25_search(session, query, search_field, limit * 2, user_id, memory_type)
                vector_results = self._vector_search(session, query, search_field, limit * 2, user_id, memory_type)
                return self._merge_results(bm25_results, vector_results, limit)

    def _bm25_search(self, session, query, field, limit, user_id, memory_type):
        """PostgreSQL 全文搜索"""
        base_query = session.query(SemanticMemoryItem)

        # 过滤条件
        if user_id:
            base_query = base_query.filter(SemanticMemoryItem.user_id == user_id)
        if memory_type:
            base_query = base_query.filter(SemanticMemoryItem.memory_type == memory_type)

        # 全文搜索
        tsvector_field = f"to_tsvector('english', {field})"
        tsquery = f"plainto_tsquery('english', :query)"

        sql = f"""
            SELECT *, ts_rank_cd({tsvector_field}, {tsquery}) as rank
            FROM semantic_memory
            WHERE {tsvector_field} @@ {tsquery}
            {"AND user_id = :user_id" if user_id else ""}
            {"AND memory_type = :memory_type" if memory_type else ""}
            ORDER BY rank DESC
            LIMIT :limit
        """

        params = {"query": query, "limit": limit}
        if user_id:
            params["user_id"] = user_id
        if memory_type:
            params["memory_type"] = memory_type

        results = session.execute(text(sql), params).fetchall()
        return [self._row_to_item(row) for row in results]

    def _vector_search(self, session, query, field, limit, user_id, memory_type):
        """向量相似度搜索"""
        query_embedding = self.embedding_model.encode(query)

        embedding_field = f"{field}_embedding"

        sql = f"""
            SELECT *, 1 - ({embedding_field} <=> :embedding::vector) as similarity
            FROM semantic_memory
            WHERE {embedding_field} IS NOT NULL
            {"AND user_id = :user_id" if user_id else ""}
            {"AND memory_type = :memory_type" if memory_type else ""}
            ORDER BY {embedding_field} <=> :embedding::vector
            LIMIT :limit
        """

        params = {"embedding": query_embedding, "limit": limit}
        if user_id:
            params["user_id"] = user_id
        if memory_type:
            params["memory_type"] = memory_type

        results = session.execute(text(sql), params).fetchall()
        return [self._row_to_item(row) for row in results]

    def merge_items(self, primary_id: str, secondary_id: str) -> SemanticMemoryItem:
        """合并两个语义记忆项"""
        with self.session_maker() as session:
            primary = session.query(SemanticMemoryItem).filter_by(id=primary_id).first()
            secondary = session.query(SemanticMemoryItem).filter_by(id=secondary_id).first()

            if not primary or not secondary:
                raise ValueError("Items not found")

            # 合并 details
            merged_details = f"{primary.details or ''}\n\n---\n\n{secondary.details or ''}".strip()

            primary.details = merged_details
            primary.details_embedding = self.embedding_model.encode(merged_details)
            primary.last_modify = {"timestamp": datetime.utcnow().isoformat(), "operation": "merged"}

            # 删除次要项
            session.delete(secondary)
            session.commit()

            return primary
```

---

## 模块二：混合搜索引擎 (Hybrid Search)

**源文件**: `mirix/services/episodic_memory_manager.py` (第 997-1361 行)

```python
# 完整可移植代码

from typing import List, Tuple, Optional, Dict, Any
from sqlalchemy import text
from sqlalchemy.orm import Session
import numpy as np

class HybridSearchEngine:
    """混合搜索引擎 - 结合 BM25 全文搜索和向量相似度搜索"""

    def __init__(
        self,
        session_maker,
        embedding_model,
        bm25_weight: float = 0.4,
        vector_weight: float = 0.6,
        rrf_k: int = 60  # Reciprocal Rank Fusion 常数
    ):
        self.session_maker = session_maker
        self.embedding_model = embedding_model
        self.bm25_weight = bm25_weight
        self.vector_weight = vector_weight
        self.rrf_k = rrf_k

    def search(
        self,
        query: str,
        table_name: str,
        text_fields: List[str],  # 用于 BM25 的文本字段
        vector_field: str,        # 向量字段名
        filters: Optional[Dict[str, Any]] = None,
        limit: int = 50
    ) -> List[Tuple[str, float]]:
        """
        混合搜索入口

        Args:
            query: 搜索查询
            table_name: 表名
            text_fields: BM25 搜索的文本字段列表
            vector_field: 向量嵌入字段名
            filters: 额外过滤条件 {"field": value}
            limit: 返回结果数量

        Returns:
            List[(id, score)]
        """
        with self.session_maker() as session:
            # 获取双倍结果用于融合
            fetch_limit = limit * 2

            # 并行执行两种搜索
            bm25_results = self._bm25_search(
                session, query, table_name, text_fields, filters, fetch_limit
            )
            vector_results = self._vector_search(
                session, query, table_name, vector_field, filters, fetch_limit
            )

            # RRF 融合
            return self._rrf_fusion(bm25_results, vector_results, limit)

    def _bm25_search(
        self,
        session: Session,
        query: str,
        table: str,
        fields: List[str],
        filters: Optional[Dict],
        limit: int
    ) -> List[Tuple[str, float]]:
        """
        PostgreSQL 全文搜索 (BM25-like)

        使用 ts_rank_cd 进行相关性评分
        """
        # 构建 tsvector 表达式
        tsvector_parts = [f"to_tsvector('english', coalesce({f}, ''))" for f in fields]
        combined_tsvector = " || ".join(tsvector_parts)

        # 构建 WHERE 子句
        where_clauses = [f"{combined_tsvector} @@ plainto_tsquery('english', :query)"]
        params = {"query": query, "limit": limit}

        if filters:
            for i, (field, value) in enumerate(filters.items()):
                where_clauses.append(f"{field} = :filter_{i}")
                params[f"filter_{i}"] = value

        where_sql = " AND ".join(where_clauses)

        sql = f"""
            SELECT id, ts_rank_cd({combined_tsvector}, plainto_tsquery('english', :query)) as score
            FROM {table}
            WHERE {where_sql}
            ORDER BY score DESC
            LIMIT :limit
        """

        results = session.execute(text(sql), params).fetchall()
        return [(row.id, row.score) for row in results]

    def _vector_search(
        self,
        session: Session,
        query: str,
        table: str,
        vector_field: str,
        filters: Optional[Dict],
        limit: int
    ) -> List[Tuple[str, float]]:
        """
        pgvector 向量相似度搜索

        使用余弦距离
        """
        # 生成查询向量
        query_embedding = self.embedding_model.encode(query)

        # 构建 WHERE 子句
        where_clauses = [f"{vector_field} IS NOT NULL"]
        params = {"embedding": query_embedding, "limit": limit}

        if filters:
            for i, (field, value) in enumerate(filters.items()):
                where_clauses.append(f"{field} = :filter_{i}")
                params[f"filter_{i}"] = value

        where_sql = " AND ".join(where_clauses)

        # 使用余弦相似度 (1 - 余弦距离)
        sql = f"""
            SELECT id, 1 - ({vector_field} <=> :embedding::vector) as score
            FROM {table}
            WHERE {where_sql}
            ORDER BY {vector_field} <=> :embedding::vector
            LIMIT :limit
        """

        results = session.execute(text(sql), params).fetchall()
        return [(row.id, row.score) for row in results]

    def _rrf_fusion(
        self,
        bm25_results: List[Tuple[str, float]],
        vector_results: List[Tuple[str, float]],
        limit: int
    ) -> List[Tuple[str, float]]:
        """
        Reciprocal Rank Fusion (RRF) 结果融合

        RRF 公式: score = sum(weight / (k + rank))
        """
        scores: Dict[str, float] = {}

        # BM25 贡献
        for rank, (doc_id, _) in enumerate(bm25_results):
            scores[doc_id] = scores.get(doc_id, 0) + self.bm25_weight / (self.rrf_k + rank + 1)

        # Vector 贡献
        for rank, (doc_id, _) in enumerate(vector_results):
            scores[doc_id] = scores.get(doc_id, 0) + self.vector_weight / (self.rrf_k + rank + 1)

        # 排序并返回
        sorted_results = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return sorted_results[:limit]

    def search_with_reranking(
        self,
        query: str,
        table_name: str,
        text_fields: List[str],
        vector_field: str,
        reranker_model,  # 可选的 cross-encoder 重排序模型
        filters: Optional[Dict] = None,
        initial_limit: int = 100,
        final_limit: int = 20
    ) -> List[Tuple[str, float]]:
        """
        带重排序的混合搜索

        先用混合搜索获取候选集，再用 cross-encoder 重排序
        """
        # 第一阶段：混合搜索
        candidates = self.search(query, table_name, text_fields, vector_field, filters, initial_limit)

        if not reranker_model or len(candidates) <= final_limit:
            return candidates[:final_limit]

        # 第二阶段：重排序
        # 获取候选文档内容
        with self.session_maker() as session:
            candidate_ids = [c[0] for c in candidates]
            docs = session.execute(
                text(f"SELECT id, {', '.join(text_fields)} FROM {table_name} WHERE id = ANY(:ids)"),
                {"ids": candidate_ids}
            ).fetchall()

        # Cross-encoder 评分
        doc_texts = {row.id: " ".join([getattr(row, f) or "" for f in text_fields]) for row in docs}
        pairs = [(query, doc_texts.get(c[0], "")) for c in candidates]

        rerank_scores = reranker_model.predict(pairs)

        # 融合原始分数和重排序分数
        final_scores = []
        for i, (doc_id, orig_score) in enumerate(candidates):
            combined_score = 0.5 * orig_score + 0.5 * rerank_scores[i]
            final_scores.append((doc_id, combined_score))

        return sorted(final_scores, key=lambda x: x[1], reverse=True)[:final_limit]
```

---

## 模块三：Active Retrieval 系统

**源文件**: 整合自 `mirix/agent/agent.py`, `mirix/topic_extraction.py`, `mirix/functions/function_sets/base.py`

```python
# 完整可移植代码

from typing import List, Dict, Optional, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timedelta
import re

@dataclass
class RetrievalResult:
    """检索结果"""
    temporal_events: List[Dict]      # 时间相关事件 (fs 层级)
    semantic_knowledge: List[Dict]   # 语义知识 (概念/人物)
    core_memory: Dict[str, str]      # 常驻用户信息
    topics: List[str]                # 提取的话题
    query_context: Dict              # 查询上下文

class TopicExtractor:
    """话题提取器"""

    def __init__(self, model_endpoint: str, model_name: str = "llama3"):
        self.endpoint = model_endpoint
        self.model = model_name
        self.system_prompt = """Extract key topics from the following conversation.
Output format: topic1; topic2; topic3
Only output the topics, no explanations.
Focus on: people names, concepts, projects, events, locations."""

    def extract(self, query: str, context: Optional[List[str]] = None) -> List[str]:
        """提取话题"""
        import httpx

        messages = [{"role": "system", "content": self.system_prompt}]

        if context:
            context_str = "\n".join(context[-5:])  # 最近 5 条上下文
            messages.append({"role": "user", "content": f"Context:\n{context_str}\n\nQuery: {query}"})
        else:
            messages.append({"role": "user", "content": query})

        try:
            response = httpx.post(
                f"{self.endpoint}/api/chat",
                json={"model": self.model, "messages": messages, "stream": False},
                timeout=30.0
            )
            response.raise_for_status()

            topics_str = response.json().get("message", {}).get("content", "")
            topics = [t.strip() for t in topics_str.split(";") if t.strip()]
            return topics[:10]  # 最多 10 个话题

        except Exception as e:
            # 降级：简单关键词提取
            return self._fallback_extract(query)

    def _fallback_extract(self, query: str) -> List[str]:
        """降级提取 - 简单关键词"""
        # 移除停用词，提取名词短语
        stop_words = {"the", "a", "an", "is", "are", "was", "were", "what", "when", "where", "how", "who"}
        words = re.findall(r'\b[A-Za-z][a-z]*(?:\s+[A-Z][a-z]*)*\b', query)
        return [w for w in words if w.lower() not in stop_words][:5]

class TimeRangeParser:
    """时间范围解析器"""

    PATTERNS = {
        "today": (0, 0),
        "yesterday": (1, 1),
        "this week": (0, 7),
        "last week": (7, 14),
        "this month": (0, 30),
        "last month": (30, 60),
        "recently": (0, 7),
    }

    def parse(self, query: str) -> Optional[Tuple[datetime, datetime]]:
        """解析查询中的时间范围"""
        query_lower = query.lower()
        now = datetime.now()

        for pattern, (start_days, end_days) in self.PATTERNS.items():
            if pattern in query_lower:
                end_time = now - timedelta(days=start_days)
                start_time = now - timedelta(days=end_days)
                return (start_time, end_time)

        # 尝试解析具体日期
        date_match = re.search(r'(\d{4}[-/]\d{1,2}[-/]\d{1,2})', query)
        if date_match:
            try:
                target_date = datetime.strptime(date_match.group(1).replace("/", "-"), "%Y-%m-%d")
                return (target_date, target_date + timedelta(days=1))
            except:
                pass

        return None

class ActiveRetriever:
    """主动检索器 - 自动检索相关记忆"""

    def __init__(
        self,
        topic_extractor: TopicExtractor,
        time_parser: TimeRangeParser,
        fs_storage,           # MainVisualizer 的 fs1-fs5 存储
        semantic_storage,     # 语义记忆存储
        core_memory_storage,  # Core Memory 存储
        hybrid_search: HybridSearchEngine
    ):
        self.topic_extractor = topic_extractor
        self.time_parser = time_parser
        self.fs_storage = fs_storage
        self.semantic_storage = semantic_storage
        self.core_memory = core_memory_storage
        self.hybrid_search = hybrid_search

    def retrieve(
        self,
        query: str,
        user_id: str,
        context: Optional[List[str]] = None,
        max_results_per_source: int = 10
    ) -> RetrievalResult:
        """
        主动检索入口

        1. 提取话题
        2. 解析时间范围
        3. 并行检索各记忆源
        4. 聚合结果
        """

        # 1. 提取话题
        topics = self.topic_extractor.extract(query, context)

        # 2. 解析时间
        time_range = self.time_parser.parse(query)

        # 3. 并行检索
        with ThreadPoolExecutor(max_workers=3) as executor:
            futures = {
                executor.submit(self._retrieve_temporal, topics, time_range, user_id, max_results_per_source): "temporal",
                executor.submit(self._retrieve_semantic, topics, user_id, max_results_per_source): "semantic",
                executor.submit(self._get_core_memory, user_id): "core"
            }

            results = {}
            for future in as_completed(futures):
                key = futures[future]
                try:
                    results[key] = future.result()
                except Exception as e:
                    results[key] = [] if key != "core" else {}

        return RetrievalResult(
            temporal_events=results.get("temporal", []),
            semantic_knowledge=results.get("semantic", []),
            core_memory=results.get("core", {}),
            topics=topics,
            query_context={"time_range": time_range, "query": query}
        )

    def _retrieve_temporal(
        self,
        topics: List[str],
        time_range: Optional[Tuple[datetime, datetime]],
        user_id: str,
        limit: int
    ) -> List[Dict]:
        """检索时间相关事件 (fs 层级)"""

        # 根据时间范围选择 fs 层级
        fs_layer = self._select_fs_layer(time_range)

        # 构建查询
        query_text = " ".join(topics)

        results = self.fs_storage.search(
            layer=fs_layer,
            query=query_text,
            time_range=time_range,
            user_id=user_id,
            limit=limit
        )

        return [self._format_temporal_result(r) for r in results]

    def _select_fs_layer(self, time_range: Optional[Tuple[datetime, datetime]]) -> str:
        """根据时间范围选择合适的 fs 层级"""
        if not time_range:
            return "fs2"  # 默认日报层

        start, end = time_range
        delta = (end - start).days

        if delta <= 1:
            return "fs1"  # 实时层
        elif delta <= 7:
            return "fs2"  # 日报层
        elif delta <= 30:
            return "fs3"  # 周记层
        elif delta <= 365:
            return "fs4"  # 月记层
        else:
            return "fs5"  # 年记层

    def _retrieve_semantic(
        self,
        topics: List[str],
        user_id: str,
        limit: int
    ) -> List[Dict]:
        """检索语义知识"""
        query_text = " ".join(topics)

        results = self.semantic_storage.search(
            query=query_text,
            search_method="hybrid",
            limit=limit,
            user_id=user_id
        )

        return [self._format_semantic_result(r) for r in results]

    def _get_core_memory(self, user_id: str) -> Dict[str, str]:
        """获取常驻用户信息"""
        blocks = self.core_memory.get_blocks(user_id=user_id)
        return {block.label: block.value for block in blocks}

    def _format_temporal_result(self, result) -> Dict:
        """格式化时间事件结果"""
        return {
            "type": "temporal_event",
            "id": result.id,
            "occurred_at": result.occurred_at.isoformat(),
            "summary": result.summary,
            "details": result.details[:500] if result.details else None,  # 截断
        }

    def _format_semantic_result(self, result) -> Dict:
        """格式化语义知识结果"""
        return {
            "type": "semantic_knowledge",
            "id": result.id,
            "name": result.name,
            "memory_type": result.memory_type,
            "summary": result.summary,
            "source": result.source,
        }

    def format_for_llm_context(self, result: RetrievalResult) -> str:
        """格式化为 LLM 上下文注入"""
        sections = []

        # Core Memory
        if result.core_memory:
            core_section = "\n".join([
                f"### {label}\n{value}"
                for label, value in result.core_memory.items()
            ])
            sections.append(f"## User Profile\n{core_section}")

        # Semantic Knowledge
        if result.semantic_knowledge:
            semantic_items = "\n".join([
                f"- **{item['name']}** ({item['memory_type']}): {item['summary']}"
                for item in result.semantic_knowledge[:5]
            ])
            sections.append(f"## Relevant Knowledge\n{semantic_items}")

        # Temporal Events
        if result.temporal_events:
            event_items = "\n".join([
                f"- [{item['occurred_at'][:10]}] {item['summary']}"
                for item in result.temporal_events[:10]
            ])
            sections.append(f"## Recent Events\n{event_items}")

        return "\n\n".join(sections)
```

---

## 模块四：Core Memory 系统

**源文件**: `mirix/orm/block.py`, `mirix/services/block_manager.py`

```python
# 完整可移植代码

from typing import List, Optional, Dict
from dataclasses import dataclass
from datetime import datetime

@dataclass
class MemoryBlock:
    """记忆块"""
    id: str
    label: str           # user_profile | persona | preferences | work_context
    value: str
    limit: int = 2000    # 字符限制
    user_id: str = None
    created_at: datetime = None
    updated_at: datetime = None

    def append(self, content: str) -> Optional[str]:
        """追加内容"""
        new_value = f"{self.value}\n{content}".strip()
        if len(new_value) > self.limit:
            return f"Exceeded {self.limit} character limit"
        self.value = new_value
        self.updated_at = datetime.utcnow()
        return None

    def rewrite(self, content: str) -> Optional[str]:
        """重写内容"""
        if len(content) > self.limit:
            return f"Exceeded {self.limit} character limit"
        self.value = content
        self.updated_at = datetime.utcnow()
        return None

class CoreMemoryManager:
    """Core Memory 管理器"""

    DEFAULT_BLOCKS = {
        "user_profile": "No user information yet.",
        "persona": "You are a helpful assistant.",
        "preferences": "No preferences set."
    }

    def __init__(self, session_maker):
        self.session_maker = session_maker

    def get_blocks(self, user_id: str) -> List[MemoryBlock]:
        """获取用户的所有记忆块"""
        with self.session_maker() as session:
            blocks = session.query(MemoryBlockORM).filter_by(user_id=user_id).all()

            if not blocks:
                # 首次访问，创建默认块
                return self._create_default_blocks(session, user_id)

            return [self._orm_to_dataclass(b) for b in blocks]

    def get_block(self, user_id: str, label: str) -> Optional[MemoryBlock]:
        """获取特定记忆块"""
        with self.session_maker() as session:
            block = session.query(MemoryBlockORM).filter_by(
                user_id=user_id, label=label
            ).first()
            return self._orm_to_dataclass(block) if block else None

    def update_block(self, user_id: str, label: str, operation: str, content: str) -> Optional[str]:
        """
        更新记忆块

        Args:
            operation: "append" | "rewrite"
        """
        with self.session_maker() as session:
            block = session.query(MemoryBlockORM).filter_by(
                user_id=user_id, label=label
            ).first()

            if not block:
                return f"Block '{label}' not found"

            block_obj = self._orm_to_dataclass(block)

            if operation == "append":
                error = block_obj.append(content)
            elif operation == "rewrite":
                error = block_obj.rewrite(content)
            else:
                return f"Unknown operation: {operation}"

            if error:
                return error

            block.value = block_obj.value
            block.updated_at = datetime.utcnow()
            session.commit()

            return None

    def compile(self, user_id: str) -> str:
        """编译所有记忆块为单一字符串"""
        blocks = self.get_blocks(user_id)
        return "\n\n".join([
            f"### {block.label.replace('_', ' ').title()}\n{block.value}"
            for block in blocks
        ])

    def _create_default_blocks(self, session, user_id: str) -> List[MemoryBlock]:
        """创建默认记忆块"""
        blocks = []
        for label, default_value in self.DEFAULT_BLOCKS.items():
            block = MemoryBlockORM(
                id=f"block-{user_id[:8]}-{label[:4]}",
                label=label,
                value=default_value,
                user_id=user_id,
                created_at=datetime.utcnow(),
                updated_at=datetime.utcnow()
            )
            session.add(block)
            blocks.append(self._orm_to_dataclass(block))
        session.commit()
        return blocks

    def _orm_to_dataclass(self, orm_obj) -> MemoryBlock:
        return MemoryBlock(
            id=orm_obj.id,
            label=orm_obj.label,
            value=orm_obj.value,
            limit=orm_obj.limit,
            user_id=orm_obj.user_id,
            created_at=orm_obj.created_at,
            updated_at=orm_obj.updated_at
        )
```

---

## 模块五：嵌入模型工厂

**源文件**: `mirix/embeddings.py`

```python
# 完整可移植代码

from typing import List, Optional, Protocol
from abc import abstractmethod

class EmbeddingModel(Protocol):
    """嵌入模型协议"""
    @abstractmethod
    def encode(self, text: str) -> List[float]:
        """将文本编码为向量"""
        ...

class OpenAIEmbedding:
    """OpenAI 嵌入模型"""

    def __init__(
        self,
        api_key: str,
        model: str = "text-embedding-3-small",
        base_url: Optional[str] = None
    ):
        from openai import OpenAI
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.model = model
        self.dimension = 1536 if "small" in model else 3072

    def encode(self, text: str) -> List[float]:
        response = self.client.embeddings.create(
            input=text,
            model=self.model
        )
        return response.data[0].embedding

class AzureOpenAIEmbedding:
    """Azure OpenAI 嵌入模型"""

    def __init__(
        self,
        api_key: str,
        endpoint: str,
        api_version: str,
        deployment: str
    ):
        from openai import AzureOpenAI
        self.client = AzureOpenAI(
            api_key=api_key,
            azure_endpoint=endpoint,
            api_version=api_version
        )
        self.deployment = deployment

    def encode(self, text: str) -> List[float]:
        response = self.client.embeddings.create(
            input=text,
            model=self.deployment
        )
        return response.data[0].embedding

class GoogleAIEmbedding:
    """Google AI (Gemini) 嵌入模型"""

    def __init__(self, api_key: str, model: str = "text-embedding-004"):
        from google import generativeai as genai
        genai.configure(api_key=api_key)
        self.model = model

    def encode(self, text: str) -> List[float]:
        from google.generativeai import embed_content
        result = embed_content(
            model=f"models/{self.model}",
            content=text,
            task_type="retrieval_document"
        )
        return result["embedding"]

class OllamaEmbedding:
    """Ollama 本地嵌入模型"""

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "nomic-embed-text"
    ):
        self.base_url = base_url
        self.model = model

    def encode(self, text: str) -> List[float]:
        import httpx
        response = httpx.post(
            f"{self.base_url}/api/embeddings",
            json={"model": self.model, "prompt": text},
            timeout=30.0
        )
        return response.json()["embedding"]

class CustomEndpointEmbedding:
    """自定义 HTTP 端点嵌入模型"""

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: Optional[str] = None
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key

    def encode(self, text: str) -> List[float]:
        import httpx
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        response = httpx.post(
            f"{self.base_url}/embeddings",
            headers=headers,
            json={"model": self.model, "input": text},
            timeout=60.0
        )

        result = response.json()

        # 处理不同的响应格式
        if isinstance(result, list):
            return result
        elif "data" in result:
            return result["data"][0]["embedding"]
        elif "embedding" in result:
            return result["embedding"]
        else:
            raise ValueError(f"Unknown response format: {result}")

def create_embedding_model(config: dict) -> EmbeddingModel:
    """
    嵌入模型工厂

    config 示例:
    {
        "provider": "openai",  # openai | azure | google | ollama | custom
        "api_key": "sk-xxx",
        "model": "text-embedding-3-small",
        "base_url": "https://api.openai.com/v1"  # 可选
    }
    """
    provider = config.get("provider", "openai")

    if provider == "openai":
        return OpenAIEmbedding(
            api_key=config["api_key"],
            model=config.get("model", "text-embedding-3-small"),
            base_url=config.get("base_url")
        )
    elif provider == "azure":
        return AzureOpenAIEmbedding(
            api_key=config["api_key"],
            endpoint=config["endpoint"],
            api_version=config.get("api_version", "2024-02-01"),
            deployment=config["deployment"]
        )
    elif provider == "google":
        return GoogleAIEmbedding(
            api_key=config["api_key"],
            model=config.get("model", "text-embedding-004")
        )
    elif provider == "ollama":
        return OllamaEmbedding(
            base_url=config.get("base_url", "http://localhost:11434"),
            model=config.get("model", "nomic-embed-text")
        )
    elif provider == "custom":
        return CustomEndpointEmbedding(
            base_url=config["base_url"],
            model=config["model"],
            api_key=config.get("api_key")
        )
    else:
        raise ValueError(f"Unknown embedding provider: {provider}")
```

---

## 使用示例

```python
# MainVisualizer 集成示例

from semantic_memory import SemanticMemoryManager
from hybrid_search import HybridSearchEngine
from active_retrieval import ActiveRetriever, TopicExtractor, TimeRangeParser
from core_memory import CoreMemoryManager
from embeddings import create_embedding_model

# 1. 初始化嵌入模型
embedding_model = create_embedding_model({
    "provider": "openai",
    "api_key": "sk-xxx",
    "model": "text-embedding-3-small"
})

# 2. 初始化存储
semantic_manager = SemanticMemoryManager(session_maker, embedding_model)
core_memory_manager = CoreMemoryManager(session_maker)
hybrid_search = HybridSearchEngine(session_maker, embedding_model)

# 3. 初始化 Active Retriever
topic_extractor = TopicExtractor("http://localhost:11434", "llama3")
time_parser = TimeRangeParser()

retriever = ActiveRetriever(
    topic_extractor=topic_extractor,
    time_parser=time_parser,
    fs_storage=your_fs_storage,
    semantic_storage=semantic_manager,
    core_memory_storage=core_memory_manager,
    hybrid_search=hybrid_search
)

# 4. 使用
query = "上周我和 John 开会讨论了什么?"
result = retriever.retrieve(query, user_id="user-123")

# 5. 注入 LLM 上下文
context = retriever.format_for_llm_context(result)
print(context)
```

---

## 依赖清单

```
# requirements.txt 新增

# 核心依赖
sqlalchemy>=2.0.0
pgvector>=0.2.0
psycopg2-binary>=2.9.0

# 嵌入模型
openai>=1.0.0
google-generativeai>=0.3.0
httpx>=0.24.0

# 搜索增强 (可选)
sentence-transformers>=2.2.0  # 用于 cross-encoder 重排序
```
